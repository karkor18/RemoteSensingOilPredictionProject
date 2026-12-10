"""Extract Sentinel-1 RTC interior and rim-zone backscatter per tank."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from .progress import ROOT
from .sentinel_checkpoints import extraction_main
from .sentinel_io import SceneDataError, read_aoi_band, signed_scene

POLARIZATIONS = ("vv", "vh")
STATS = ("vv_db_mean", "vv_db_median", "vv_db_p90", "vh_db_mean", "vh_db_median", "vh_vv_ratio_db")
METRIC_FIELDS = [
    ("interior_pixel_count", pa.int32()), ("valid_pixel_count", pa.int32()), ("valid_pixel_frac", pa.float32()),
    ("rim_pixel_count", pa.int32()), ("rim_valid_pixel_count", pa.int32()), ("rim_valid_pixel_frac", pa.float32()),
    *[(stat, pa.float32()) for stat in STATS],
    *[(f"rim_{stat}", pa.float32()) for stat in STATS],
]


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


def extract_scene(collection, scene: dict, grid, zones) -> list[dict]:
    if (scene["orbit_state"] not in {"ascending", "descending"} or scene["relative_orbit"] is None
            or not 1 <= scene["relative_orbit"] <= 175):
        raise SceneDataError("Missing or invalid Sentinel-1 orbit state or relative orbit.")
    item = signed_scene(collection, scene["item_id"], POLARIZATIONS)
    vv, vh = (read_aoi_band(item.assets[band], grid, item_epsg=scene["epsg"]) for band in POLARIZATIONS)
    return sar_observations(zones, vv, vh)


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    return extraction_main(argv, root=root, sensor="s1", description=__doc__,
                           metric_fields=METRIC_FIELDS, read_scene=extract_scene)


if __name__ == "__main__":
    raise SystemExit(main())
