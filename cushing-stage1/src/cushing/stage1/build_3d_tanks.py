"""Build a fitted-circle and LiDAR shell benchmark from tank polygons."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import pandas as pd
import pyogrio
import shapely
from shapely.geometry import box

from .circle_fit import METRIC_CRS, CircleFit, fit_circle
from .common import ROOT
from .lidar_height import (
    DEFAULT_CACHE, TILE_SIZE_M, EptReadError, EptSource, ShellMeasurement, measure_shell, tank_bounds,
)

OUTPUT_LAYER = "tanks_3d"
INPUT_FIELDS = ("tank_id", "detection_id", "roof_type", "confidence", "naip_year", "review_status")
FLOAT_FIELDS = (
    "confidence", "center_x", "center_y", "center_lon", "center_lat", "radius_m", "circularity",
    "fit_rmse_m", "fit_iou", "ground_elev_m", "rim_elev_m", "interior_roof_elev_m", "rim_height_m",
    "shell_capacity_bbl", "ground_slope", "ground_residual_iqr_m", "rim_sector_iqr_m",
    "height_sensitivity_m",
)
COUNT_FIELDS = ("ground_pts", "rim_pts", "interior_pts", "ground_sectors", "rim_sectors")


def read_footprints(path, layer, accepted_only):
    info = pyogrio.read_info(path, layer=layer)
    layer = info["layer_name"]
    fields = set(info["fields"])
    if accepted_only and "review_status" not in fields:
        raise ValueError("--accepted-only requires a review_status field.")
    footprints = gpd.read_file(
        path, layer=layer, engine="pyogrio", fid_as_index=True,
        columns=[name for name in INPUT_FIELDS if name in fields],
        where="review_status = 'accepted'" if accepted_only else None,
    )
    if footprints.crs is None:
        raise ValueError("The footprints must have a declared CRS.")
    return footprints.to_crs(METRIC_CRS), layer


def _tank_ids(footprints, layer):
    ids = pd.Series(pd.NA, index=footprints.index, dtype="string")
    for field in ("tank_id", "detection_id"):
        if field in footprints:
            values = footprints[field].astype("string").str.strip()
            ids = ids.fillna(values.where(values.ne("")))
    missing = ids.isna()
    ids.loc[missing] = [f"{layer}:{fid}" for fid in ids.index[missing]]
    if not ids.is_unique:
        raise ValueError("Input tank IDs must be unique.")
    return ids


def _measure_tiles(selected, fits, neighbor_footprints, source, provenance):
    tiles = defaultdict(list)
    for fid, fit in fits.items():
        if fit.radius_m is not None:
            tile = (floor(fit.center_x / TILE_SIZE_M), floor(fit.center_y / TILE_SIZE_M))
            tiles[tile].append((fid, tank_bounds(fit)))

    neighbors_index = neighbor_footprints.sindex
    for tile, members in tiles.items():
        # Reuse windows from earlier per-tank runs. A tile query's bounds stay fixed
        # for these members even when individual caches already cover some of them.
        cached = {}
        if len(members) > 1:
            for fid, bounds in members:
                points = source.cached(bounds)
                if points is not None:
                    cached[fid] = points

        tile_points = None
        if len(cached) < len(members):
            bounds = [window for _, window in members]
            west, south, east, north = zip(*bounds)
            try:
                tile_points = source.read((min(west), min(south), max(east), max(north)))
            except EptReadError as exc:
                logging.getLogger(__name__).warning("EPT tile %s failed for %d tanks: %s",
                                                    tile, len(members) - len(cached), exc)

        for fid, bounds in members:
            points = cached.get(fid, tile_points)
            if points is None:
                yield fid, ShellMeasurement(qa_flags=("ept_read_failed",))
                continue
            west, south, east, north = bounds
            x, y = points["X"], points["Y"]
            points = points[(x >= west) & (x <= east) & (y >= south) & (y <= north)]
            positions = neighbors_index.query(box(*bounds).buffer(1))
            candidates = neighbor_footprints.iloc[positions]
            candidates = candidates[candidates.index != fid]
            neighbors = shapely.union_all(candidates.buffer(1).array) if len(candidates) else None
            row = selected.loc[fid]
            roof = row.get("roof_type")
            year = row.get("naip_year")
            yield fid, measure_shell(
                points, fits[fid], neighbors=neighbors, roof_type=str(roof) if pd.notna(roof) else None,
                naip_year=int(year) if pd.notna(year) else None,
                survey_start=provenance["lidar_survey_start"], survey_end=provenance["lidar_survey_end"],
            )


def build_tanks(footprints, layer, source, *, limit=None, progress=None):
    ids = _tank_ids(footprints, layer)
    neighbor_footprints = footprints.geometry[
        footprints.geom_type.isin(["Polygon", "MultiPolygon"]) & footprints.is_valid]
    if "review_status" in footprints:
        neighbor_footprints = neighbor_footprints[
            footprints.loc[neighbor_footprints.index, "review_status"].fillna("").ne("rejected")]
    provenance = source.provenance()
    selected = footprints.iloc[:limit]
    fits = {}
    for done, (fid, geometry) in enumerate(selected.geometry.items(), start=1):
        fits[fid] = fit_circle(geometry)
        if progress is not None:
            progress("Circle fitting", done, len(selected))
    measurements = {}
    unfitted = sum(fit.radius_m is None for fit in fits.values())
    if progress is not None:
        progress("LiDAR measurements", unfitted, len(selected))
    for done, (fid, measurement) in enumerate(
        _measure_tiles(selected, fits, neighbor_footprints, source, provenance), start=unfitted + 1
    ):
        measurements[fid] = measurement
        if progress is not None:
            progress("LiDAR measurements", done, len(selected))
    records, circles = [], []
    flag_counts = Counter()
    for fid, row in selected.iterrows():
        fit = fits[fid]
        measurement = measurements.get(fid, ShellMeasurement())
        roof_type = row.get("roof_type")
        roof_type = str(roof_type) if pd.notna(roof_type) else None
        naip_year = row.get("naip_year")
        naip_year = int(naip_year) if pd.notna(naip_year) else None

        fit_fields = vars(fit).copy()
        circles.append(fit_fields.pop("geometry"))
        flags = fit_fields.pop("qa_flags") + measurement.qa_flags
        flag_counts.update(flags)
        records.append({
            **fit_fields, **asdict(measurement), **provenance,
            "tank_id": ids.loc[fid], "roof_type": roof_type, "naip_year": naip_year,
            "confidence": row.get("confidence"), "review_status": row.get("review_status"),
            "input_layer": layer, "qa_flags": json.dumps(flags, separators=(",", ":")),
        })

    columns = ("tank_id", "roof_type", "confidence", "naip_year", "review_status", "input_layer",
               *[name for name in vars(CircleFit()) if name not in ("geometry", "qa_flags")],
               *asdict(ShellMeasurement()), *provenance)
    attributes = pd.DataFrame.from_records(records, columns=columns)
    dtypes = dict.fromkeys(columns, "string")
    dtypes.update(dict.fromkeys(FLOAT_FIELDS, "float64"))
    dtypes.update(dict.fromkeys(COUNT_FIELDS, "int64"))
    dtypes["naip_year"] = "Int64"
    output = gpd.GeoDataFrame(attributes.astype(dtypes), geometry=circles, crs=METRIC_CRS)
    return output, flag_counts


def tank_progress(phase, done, total):
    """Write count-based progress without adding an environment dependency."""
    if sys.stderr.isatty() or done in (0, 1, total) or done % 25 == 0:
        filled = 24 * done // max(total, 1)
        bar = "#" * filled + "-" * (24 - filled)
        inline = sys.stderr.isatty() and done < total
        print(f"{phase:18} [{bar}] {done}/{total} tanks", file=sys.stderr,
              end="\r" if inline else "\n", flush=True)


def write_tanks(tanks, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".m4-", dir=output.parent) as work:
        temporary = Path(work) / output.name
        if output.suffix.lower() == ".gpkg":
            tanks.to_file(temporary, layer=OUTPUT_LAYER, driver="GPKG", engine="pyogrio",
                          geometry_type="Polygon", index=False)
        else:
            tanks.to_parquet(temporary, index=False)
        temporary.replace(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input GeoPackage")
    parser.add_argument("--layer", help="GeoPackage layer (defaults to its first layer)")
    parser.add_argument("--accepted-only", action="store_true", help="Select review_status='accepted'")
    parser.add_argument("--output", required=True, type=Path, help="Output .gpkg or .parquet")
    parser.add_argument("--limit", type=int, help="Process only the first N eligible tanks")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="Disk cache for EPT extracts")
    parser.add_argument("--cache-only", action="store_true", help="Use local EPT extracts only")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")
    if args.output.suffix.lower() not in {".gpkg", ".parquet"}:
        parser.error("--output must end in .gpkg or .parquet.")
    if args.input.resolve() == args.output.resolve():
        parser.error("--input and --output must be different files.")

    footprints, layer = read_footprints(args.input, args.layer, args.accepted_only)
    source = EptSource(args.cache_dir, cache_only=args.cache_only)
    tanks, flags = build_tanks(footprints, layer, source, limit=args.limit, progress=tank_progress)
    write_tanks(tanks, args.output)
    print(json.dumps({
        "eligible_tanks": len(footprints), "output_tanks": len(tanks),
        "fitted_circles": int(tanks.radius_m.count()), "estimated_heights": int(tanks.rim_height_m.count()),
        "estimated_shell_capacity_bbl": (float(tanks.shell_capacity_bbl.sum())
                                         if tanks.shell_capacity_bbl.notna().any() else None),
        "ground_pts": int(tanks.ground_pts.sum()), "rim_pts": int(tanks.rim_pts.sum()),
        "interior_pts": int(tanks.interior_pts.sum()), "qa_flag_counts": dict(flags),
        "output": str(args.output),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
