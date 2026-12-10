"""Extract native 10 m visible reflectance patches for clear Sentinel-2 tank passes."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from .extract_s2 import BANDS, CLEAR_SCL, boa_calibration, surface_reflectance
from .features import CLEAR_FRACTION, S2_OBSERVATIONS, S2_PATCH_FILE
from .progress import ROOT, progress, project_lock
from .registry import DEFAULT_REGISTRY
from .sentinel_checkpoints import _sha_file, checkpoint_signature, process_year
from .sentinel_grid import RESOLUTION_M, Grid, load_cushing
from .sentinel_io import SceneDataError, read_aoi_band, read_with_retry, safe_error, signed_scene
from .stac_discovery import COLLECTIONS, catalog_path, open_stac

VISIBLE_BANDS = BANDS[:3]
PATCH_CHECKPOINT_VERSION = "s2-patches-v1"
PATCH_PADDING_M = RESOLUTION_M
PATCH_SCHEMA = pa.schema([
    ("item_id", pa.string()), ("tank_id", pa.string()), ("date_utc", pa.date32()),
    ("x0", pa.float64()), ("y0", pa.float64()), ("pixel_size", pa.float64()),
    ("visible_brightness", pa.list_(pa.list_(pa.float16()))),
    ("scl_clear_mask", pa.list_(pa.list_(pa.uint8()))),
], metadata={b"crs": b"EPSG:32614"})


def select_clear_scenes(observations: pd.DataFrame, catalog: pa.Table, min_clear_tanks: int = 1) -> list[dict]:
    """Count distinct clear tanks per item and keep only their IDs for extraction."""
    if min_clear_tanks < 1:
        raise ValueError("--min-clear-tanks must be at least one.")
    clear = observations.loc[observations.valid_pixel_frac.between(CLEAR_FRACTION, 1), ["item_id", "tank_id"]]
    if clear.isna().any().any():
        raise ValueError("Clear observations require both item_id and tank_id.")
    by_item = clear.groupby("item_id").tank_id.agg(lambda ids: sorted(set(ids)))
    eligible = by_item.loc[by_item.map(len) >= min_clear_tanks].to_dict()
    scenes = catalog.to_pylist()
    item_ids = {scene["item_id"] for scene in scenes}
    if len(item_ids) != len(scenes) or not eligible.keys() <= item_ids:
        raise ValueError("The STAC catalog must contain each eligible observation item exactly once.")
    return [{**scene, "tank_ids": eligible[scene["item_id"]]} for scene in scenes if scene["item_id"] in eligible]


def tank_windows(tanks, grid: Grid) -> dict:
    """Precompute footprint crops with one extra native pixel around the rim."""
    windows = {}
    inverse = ~grid.transform
    for tank in tanks.itertuples():
        west, south, east, north = tank.geometry.bounds
        left, top = inverse @ (west - PATCH_PADDING_M, north + PATCH_PADDING_M)
        right, bottom = inverse @ (east + PATCH_PADDING_M, south - PATCH_PADDING_M)
        r0, c0 = np.maximum(0, np.floor([top, left]).astype(int))
        r1, c1 = np.minimum(grid.shape, np.ceil([bottom, right]).astype(int))
        if r0 >= r1 or c0 >= c1:
            raise ValueError(f"Tank {tank.tank_id} does not intersect the AOI grid.")
        x0, y0 = grid.transform @ (c0, r0)
        windows[tank.tank_id] = (slice(r0, r1), slice(c0, c1), x0, y0)
    return windows


def crop_patches(scene, windows, brightness: np.ndarray, scl: np.ndarray) -> list[dict]:
    clear = np.isin(scl, CLEAR_SCL)
    rows = []
    for tank_id in scene["tank_ids"]:
        row, col, x0, y0 = windows[tank_id]
        rows.append({
            "tank_id": tank_id, "x0": x0, "y0": y0, "pixel_size": float(RESOLUTION_M),
            "visible_brightness": list(brightness[row, col].astype(np.float16)),
            "scl_clear_mask": list(clear[row, col].astype(np.uint8)),
        })
    return rows


def extract_scene(collection, scene: dict, grid: Grid, windows: dict, session: requests.Session) -> list[dict]:
    item = signed_scene(collection, scene["item_id"], (*VISIBLE_BANDS, "SCL", "product-metadata"))
    response = session.get(item.assets["product-metadata"].href, timeout=(10, 45))
    response.raise_for_status()
    quantification, offsets = boa_calibration(response.content)
    brightness = np.zeros(grid.shape, dtype=np.float32)
    for band, offset in zip(VISIBLE_BANDS, offsets[:len(VISIBLE_BANDS)], strict=True):
        dn = read_aoi_band(item.assets[band], grid, item_epsg=scene["epsg"])
        brightness += surface_reflectance(dn, quantification, offset)
    brightness /= len(VISIBLE_BANDS)
    scl = read_aoi_band(item.assets["SCL"], grid, item_epsg=scene["epsg"])
    return crop_patches(scene, windows, brightness, scl)


def merge_years(paths: list[Path], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=".stage2-", suffix=".parquet", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with pq.ParquetWriter(temporary, PATCH_SCHEMA, compression="zstd") as writer:
            with progress("Merging yearly patch tables", total=len(paths), unit="year") as bar:
                for path in paths:
                    for batch in pq.ParquetFile(path).iter_batches():
                        writer.write_batch(batch)
                    bar.update()
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def run_extraction(root: Path, registry_path: Path, min_clear_tanks: int) -> tuple[Path, int, int]:
    fields = ["item_id", "datetime_utc", "date_utc", "epsg", "stac_updated_utc", "product_generated_utc"]
    with project_lock(root):
        observations = pd.read_parquet(root / S2_OBSERVATIONS, columns=["item_id", "tank_id", "valid_pixel_frac"])
        catalog = pq.read_table(catalog_path(root, "s2"), columns=fields)
    scenes = select_clear_scenes(observations, catalog, min_clear_tanks)
    if not scenes:
        raise ValueError("No eligible clear Sentinel-2 scenes at the requested tank threshold.")
    tanks, _, grid = load_cushing(registry_path)
    windows = tank_windows(tanks, grid)
    unknown = {tank_id for scene in scenes for tank_id in scene["tank_ids"] if tank_id not in windows}
    if unknown:
        raise ValueError(f"Clear observations contain {len(unknown)} tank IDs absent from the registry.")
    registry_sha = _sha_file(registry_path)
    years = defaultdict(list)
    for scene in scenes:
        years[scene["date_utc"].year].append(scene)

    collection = None
    paths, failed, rows = [], 0, 0
    with requests.Session() as session:
        def load(scene):
            nonlocal collection
            if collection is None:
                collection = open_stac().get_collection(COLLECTIONS["s2"])
                if collection is None:
                    raise SceneDataError("Sentinel-2 L2A collection is unavailable.")
            return extract_scene(collection, scene, grid, windows, session)

        with progress("Sentinel-2 patch years", total=len(years), unit="year") as bar:
            for year, selected in sorted(years.items()):
                path = root / "data/interim/s2_patches_yearly" / f"s2_patches_{year}.parquet"
                signature = checkpoint_signature(selected, registry_sha, PATCH_CHECKPOINT_VERSION)
                result = process_year(path, selected, PATCH_SCHEMA, signature,
                                      lambda scene: read_with_retry(lambda: load(scene), scene["item_id"]),
                                      time_column="date_utc")
                paths.append(path)
                failed += len(result["failed_items"])
                rows += result["rows"]
                bar.set_postfix_str(f"{year}, {result['succeeded']}/{len(selected)} successful", refresh=False)
                bar.update()
    if failed:
        raise ValueError(f"{failed} clear scenes failed. Rerun to retry them from the yearly checkpoints.")
    output = root / S2_PATCH_FILE
    merge_years(paths, output)
    return output, rows, len(scenes)


def main(argv=None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--min-clear-tanks", type=int, default=1,
                        help="Minimum distinct tanks with at least 50%% valid pixels in an item (default: 1).")
    args = parser.parse_args(argv)
    try:
        with project_lock(root, name="s2-patches", blocking=False):
            output, rows, scenes = run_extraction(root, args.registry_path, args.min_clear_tanks)
    except KeyboardInterrupt:
        print("Patch extraction interrupted. Rerun to resume from the yearly checkpoints.", file=sys.stderr)
        return 130
    except (OSError, KeyError, ValueError) as error:
        print(f"Sentinel-2 patch extraction stopped: {safe_error(error)}", file=sys.stderr)
        return 1
    print(f"Published {rows:,} clear tank patches from {scenes:,} scenes to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
