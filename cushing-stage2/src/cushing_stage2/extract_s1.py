"""Extract Sentinel-1 RTC interior and rim-zone backscatter per tank."""

from __future__ import annotations

import argparse
from math import cos, isfinite, radians, sin, tan
from pathlib import Path

import numpy as np
import pyarrow as pa
from pyproj import Proj

from .progress import ROOT
from .sentinel_checkpoints import extraction_main
from .sentinel_grid import EPSG, TankZones, pixel_distances
from .sentinel_io import SceneDataError, read_aoi_band, signed_scene

POLARIZATIONS = ("vv", "vh")
STATS = ("vv_db_mean", "vv_db_median", "vv_db_p90", "vh_db_mean", "vh_db_median", "vh_vv_ratio_db")
METRIC_FIELDS = [
    ("interior_pixel_count", pa.int32()), ("valid_pixel_count", pa.int32()), ("valid_pixel_frac", pa.float32()),
    ("rim_pixel_count", pa.int32()), ("rim_valid_pixel_count", pa.int32()), ("rim_valid_pixel_frac", pa.float32()),
    *[(stat, pa.float32()) for stat in STATS],
    *[(f"rim_{stat}", pa.float32()) for stat in STATS],
]
LAYOVER_VARIANT = "s1_layover"
# Nominal true-north radar-to-ground azimuths for right-looking Sentinel-1 at Cushing.
NOMINAL_LOOK = {"ascending": 77.0, "descending": 283.0}
LAYOVER_FIELDS = [
    ("layover_incidence_deg", pa.float32()), ("layover_incidence_source", pa.string()),
    ("layover_look_azimuth_deg", pa.float32()), ("layover_azimuth_source", pa.string()),
    ("layover_east_m", pa.float32()), ("layover_north_m", pa.float32()),
]


def layover_shift(rim_height_m: float, incidence_deg: float, orbit_state: str,
                  look_azimuth_deg: float | None = None, *, convergence_deg: float = 0.0) -> tuple[float, float]:
    """Return the UTM easting and northing displacement toward the radar."""
    orbit = orbit_state.lower()
    if orbit not in NOMINAL_LOOK:
        raise ValueError(f"Unknown Sentinel-1 orbit state: {orbit_state}.")
    if not isfinite(rim_height_m) or rim_height_m < 0:
        raise ValueError("Rim height must be finite and nonnegative.")
    if not 0 < incidence_deg < 90:
        raise ValueError("Sentinel-1 incidence must be between 0 and 90 degrees from vertical.")
    look = NOMINAL_LOOK[orbit] if look_azimuth_deg is None else look_azimuth_deg
    if not 0 <= look <= 360 or not isfinite(convergence_deg):
        raise ValueError("Invalid Sentinel-1 look azimuth or UTM convergence.")
    toward_sensor = radians(look + 180 - convergence_deg)
    distance = rim_height_m / tan(radians(incidence_deg))
    east, north = distance * sin(toward_sensor), distance * cos(toward_sensor)
    if distance and east * (-1 if orbit == "ascending" else 1) <= 1e-12:
        raise ValueError("The look azimuth is inconsistent with the right-looking orbit direction.")
    return east, north


def _shifted_zones(tanks, zones, grid, scene, properties, nominal_incidence):
    incidence = properties.get("view:incidence_angle")
    incidence_source = "view:incidence_angle"
    if incidence is None:
        incidence = nominal_incidence
        incidence_source = "nominal"
    if incidence is None:
        raise SceneDataError("No view:incidence_angle. Provide --nominal-incidence-deg for a sensitivity run.")
    orbit = scene["orbit_state"]
    look = properties.get("view:azimuth")
    azimuth_source = "view:azimuth" if look is not None else "nominal orbit"
    try:
        look = float(look) if look is not None else NOMINAL_LOOK[orbit]
        incidence = float(incidence)
    except (TypeError, ValueError) as exc:
        raise SceneDataError("Nonnumeric Sentinel-1 incidence or azimuth metadata.") from exc
    convergence = Proj(f"EPSG:{EPSG}").get_factors(*grid.centroid_lonlat).meridian_convergence
    x_pixels, y_pixels = grid.pixel_centers()
    centers = tanks.geometry.centroid
    x_centers = tanks.get("center_x", centers.x)
    y_centers = tanks.get("center_y", centers.y)
    shifted, geometry = [], []
    for zone, x, y, h, radius in zip(zones, x_centers, y_centers, tanks.rim_height_m, tanks.radius_m, strict=True):
        east = north = None
        if np.isfinite(h):
            try:
                east, north = layover_shift(h, incidence, orbit, look, convergence_deg=convergence)
            except ValueError as exc:
                raise SceneDataError(str(exc)) from exc
            indexes, distance = pixel_distances(x_pixels, y_pixels, x + east, y + north, radius, 1.15)
            zone = TankZones(zone.tank_id, indexes[distance <= 0.9], zone.exterior,
                             indexes[(distance >= 0.8) & (distance <= 1.15)])
        shifted.append(zone)
        geometry.append({
            "layover_incidence_deg": incidence, "layover_incidence_source": incidence_source,
            "layover_look_azimuth_deg": look, "layover_azimuth_source": azimuth_source,
            "layover_east_m": east, "layover_north_m": north,
        })
    return shifted, geometry


def linear_to_db(backscatter: np.ndarray) -> np.ndarray:
    result = np.full(backscatter.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(backscatter) & (backscatter > 0)
    result[valid] = 10 * np.log10(backscatter[valid])
    return result


def _zone_stats(vv: np.ndarray, vh: np.ndarray, valid: np.ndarray, indexes: np.ndarray) -> dict:
    hits = indexes[valid[indexes]]
    result = {
        "pixel_count": len(indexes), "valid_pixel_count": len(hits),
        "valid_pixel_frac": len(hits) / len(indexes) if len(indexes) else None,
    }
    if len(hits):
        a, b = vv[hits], vh[hits]
        result.update(zip(STATS, (np.mean(a), np.median(a), np.percentile(a, 90),
                                  np.mean(b), np.median(b), np.mean(b - a)), strict=True))
    return result


def sar_observations(zones, vv_linear: np.ndarray, vh_linear: np.ndarray) -> list[dict]:
    vv = linear_to_db(vv_linear).ravel()
    vh = linear_to_db(vh_linear).ravel()
    valid = np.isfinite(vv) & np.isfinite(vh)
    observations = []
    for zone in zones:
        interior = _zone_stats(vv, vh, valid, zone.interior)
        rim = _zone_stats(vv, vh, valid, zone.rim)
        observations.append({
            "tank_id": zone.tank_id, "interior_pixel_count": interior.pop("pixel_count"), **interior,
            **{f"rim_{key}": value for key, value in rim.items()},
        })
    return observations


def extract_scene(collection, scene: dict, grid, zones, *, tanks=None, nominal_incidence=None) -> list[dict]:
    if (scene["orbit_state"] not in {"ascending", "descending"} or scene["relative_orbit"] is None
            or not 1 <= scene["relative_orbit"] <= 175):
        raise SceneDataError("Missing or invalid Sentinel-1 orbit state or relative orbit.")
    item = signed_scene(collection, scene["item_id"], POLARIZATIONS)
    if tanks is not None:
        zones, geometry = _shifted_zones(tanks, zones, grid, scene, item.properties, nominal_incidence)
    vv, vh = (read_aoi_band(item.assets[band], grid, item_epsg=scene["epsg"]) for band in POLARIZATIONS)
    observations = sar_observations(zones, vv, vh)
    if tanks is not None:
        for observation, shift in zip(observations, geometry, strict=True):
            observation.update(shift)
    return observations


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layover", action="store_true", help="Write a separate layover-adjusted observation table.")
    parser.add_argument("--nominal-incidence-deg", type=float,
                        help="Use this angle only for scenes missing incidence metadata in a layover sensitivity run.")

    def configure(args):
        nominal = args.nominal_incidence_deg
        if nominal is not None and (not args.layover or not 0 < nominal < 90):
            parser.error("--nominal-incidence-deg requires --layover and an angle between 0 and 90 degrees.")
        if not args.layover:
            return {}

        def bind_reader(tanks):
            def read_scene(collection, scene, grid, zones):
                return extract_scene(collection, scene, grid, zones, tanks=tanks, nominal_incidence=nominal)
            return read_scene

        return {"variant": LAYOVER_VARIANT, "variant_settings": {"nominal_incidence_deg": nominal},
                "bind_reader": bind_reader, "metric_fields": [*METRIC_FIELDS, *LAYOVER_FIELDS]}

    return extraction_main(argv, root=root, sensor="s1", description=__doc__,
                           metric_fields=METRIC_FIELDS, read_scene=extract_scene,
                           parser=parser, configure=configure)


if __name__ == "__main__":
    raise SystemExit(main())
