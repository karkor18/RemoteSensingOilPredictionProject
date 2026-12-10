"""Load the Stage 1 GeoParquet handoff for external floating-roof tanks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

from .progress import ROOT, finish_run, progress

DEFAULT_REGISTRY = ROOT.parent / "cushing-stage1/data/final/cushing_tanks_3d.parquet"
FLOATING_ROOF = "external_floating_roof"
HEIGHT_COLUMNS = ("roof_type", "rim_height_m", "lidar_qa_status")
QA_STATUSES = ("measured", "measured_with_flags", "unresolved")


def load_registry(path: Path = DEFAULT_REGISTRY, *, floating_only: bool = True) -> gpd.GeoDataFrame:
    with progress("Loading Stage 1 registry", total=2) as bar:
        if not path.is_file():
            raise FileNotFoundError(f"Stage 1 registry was not found at {path.resolve()}.")
        registry = gpd.read_parquet(path)
        bar.update()

        missing = sorted({"tank_id", *HEIGHT_COLUMNS} - set(registry.columns))
        if missing:
            raise ValueError(f"Stage 1 registry is missing columns: {', '.join(missing)}.")
        tanks = registry.loc[registry["roof_type"].eq(FLOATING_ROOF)].copy() if floating_only else registry
        if tanks["tank_id"].isna().any() or tanks["tank_id"].duplicated().any():
            raise ValueError("Registry tank IDs must be nonnull and unique.")
        bar.update()
    return tanks


def summarize_heights(tanks: pd.DataFrame) -> dict:
    with progress("Checking LiDAR heights", total=2) as bar:
        status = tanks["lidar_qa_status"]
        missing = tanks["rim_height_m"].isna()
        if not status.isin(QA_STATUSES).all() or not status.eq("unresolved").eq(missing).all():
            raise ValueError("LiDAR QA status must agree with measured and null rim heights.")
        bar.update()

        summary = {
            "tanks": len(tanks),
            "measured_heights": int((~missing).sum()),
            "null_heights": int(missing.sum()),
            "lidar_qa_status": {name: int(status.eq(name).sum()) for name in QA_STATUSES},
        }
        bar.update()
    return summary


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY)
    args = parser.parse_args(argv)

    try:
        summary = summarize_heights(load_registry(args.registry_path))
        print(f"External floating-roof tanks: {summary['tanks']}")
        print(f"Rim heights: {summary['measured_heights']} measured, {summary['null_heights']} null")
        for status, count in summary["lidar_qa_status"].items():
            print(f"  {status}: {count}")
    except (OSError, ValueError) as error:
        print(f"Registry handoff failed: {error}", file=sys.stderr)
        return 1
    finally:
        finish_run(root, "S2-M0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
