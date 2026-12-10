"""Extract 10 m Sentinel-2 surface reflectance and solar angles per tank."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import requests
from pvlib.solarposition import get_solarposition

from .progress import ROOT
from .sentinel_checkpoints import extraction_main
from .sentinel_io import SceneDataError, read_aoi_band, signed_scene

BANDS = ("B02", "B03", "B04", "B08")
BOA_BAND_IDS = (1, 2, 3, 7)
CLEAR_SCL = (2, 4, 5, 6)
STAT_BANDS = (*[band.lower() for band in BANDS], "brightness")
STATS = ("mean", "median", "p10", "p90")
STAT_COLUMNS = [f"{band}_{stat}" for band in STAT_BANDS for stat in STATS]
SOLAR_COLUMNS = ("solar_zenith_deg", "solar_azimuth_deg", "solar_elevation_deg")
METRIC_FIELDS = [
    ("interior_pixel_count", pa.int32()), ("valid_pixel_count", pa.int32()),
    ("exterior_valid_pixel_count", pa.int32()), ("valid_pixel_frac", pa.float32()),
    *[(column, pa.float32()) for column in (*STAT_COLUMNS, "exterior_brightness_median", *SOLAR_COLUMNS)],
]


def boa_calibration(xml: bytes) -> tuple[float, tuple[float, ...]]:
    try:
        elements = list(ET.fromstring(xml).iter())
        values = {element.tag.rsplit("}", 1)[-1]: element.text for element in elements}
        quantification = float(values.get("BOA_QUANTIFICATION_VALUE") or values["L2A_BOA_QUANTIFICATION_VALUE"])
        if not np.isfinite(quantification) or quantification <= 0:
            raise ValueError
        offsets = {
            int(element.attrib["band_id"]): float(element.text)
            for element in elements if element.tag.rsplit("}", 1)[-1] == "BOA_ADD_OFFSET"
        }
        if not offsets and float(values.get("PROCESSING_BASELINE") or 0) >= 4:
            raise ValueError
        wanted = tuple(offsets[band_id] if offsets else 0.0 for band_id in BOA_BAND_IDS)
        if not np.isfinite(wanted).all():
            raise ValueError
    except (ET.ParseError, KeyError, TypeError, ValueError) as error:
        raise SceneDataError("Invalid BOA quantification or band offsets in Sentinel-2 product XML.") from error
    return quantification, wanted


def surface_reflectance(dn: np.ndarray, quantification: float, offset: float) -> np.ndarray:
    return np.where(dn > 0, (dn + offset) / quantification, np.nan)


def solar_angles(time_utc, centroid_lonlat: tuple[float, float]) -> dict:
    longitude, latitude = centroid_lonlat
    times = pd.DatetimeIndex([pd.to_datetime(time_utc, utc=True)])
    sun = get_solarposition(times, latitude, longitude).iloc[0]
    return dict(zip(SOLAR_COLUMNS, (sun.zenith, sun.azimuth, sun.elevation), strict=True))


def optical_observations(zones, bands: dict[str, np.ndarray], scl: np.ndarray) -> list[dict]:
    clear = np.isin(scl.ravel(), CLEAR_SCL)
    reflectances = np.stack([bands[band].ravel() for band in BANDS])
    brightness = reflectances[:3].mean(axis=0)
    interior_valid = clear & np.isfinite(reflectances).all(axis=0)
    exterior_valid = clear & np.isfinite(brightness)
    values = np.vstack([reflectances, brightness])
    observations = []
    for zone in zones:
        interior = zone.interior[interior_valid[zone.interior]]
        exterior = zone.exterior[exterior_valid[zone.exterior]]
        count = len(zone.interior)
        row = {
            "tank_id": zone.tank_id, "interior_pixel_count": count, "valid_pixel_count": len(interior),
            "valid_pixel_frac": len(interior) / count if count else None,
            "exterior_valid_pixel_count": len(exterior),
            "exterior_brightness_median": float(np.median(brightness[exterior])) if len(exterior) else None,
        }
        if len(interior):
            samples = values[:, interior]
            stats = np.column_stack((samples.mean(axis=1), np.percentile(samples, [50, 10, 90], axis=1).T))
            row.update(zip(STAT_COLUMNS, stats.ravel(), strict=True))
        observations.append(row)
    return observations


def extract_scene(collection, scene: dict, grid, zones, session: requests.Session) -> list[dict]:
    item = signed_scene(collection, scene["item_id"], (*BANDS, "SCL", "product-metadata"))
    response = session.get(item.assets["product-metadata"].href, timeout=(10, 45))
    response.raise_for_status()
    quantification, offsets = boa_calibration(response.content)
    reflectances = {}
    for band, offset in zip(BANDS, offsets, strict=True):
        dn = read_aoi_band(item.assets[band], grid, item_epsg=scene["epsg"])
        reflectances[band] = surface_reflectance(dn, quantification, offset)
    scl = read_aoi_band(item.assets["SCL"], grid, item_epsg=scene["epsg"])
    angles = solar_angles(scene["datetime_utc"], grid.centroid_lonlat)
    return [{**row, **angles} for row in optical_observations(zones, reflectances, scl)]


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    with requests.Session() as session:
        def read_scene(collection, scene, grid, zones):
            return extract_scene(collection, scene, grid, zones, session)

        return extraction_main(argv, root=root, sensor="s2", description=__doc__,
                               metric_fields=METRIC_FIELDS, read_scene=read_scene)


if __name__ == "__main__":
    raise SystemExit(main())
