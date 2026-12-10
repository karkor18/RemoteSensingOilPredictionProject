"""Compare original and layover-adjusted SAR masks on matched scenes and folds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .extract_s1 import LAYOVER_VARIANT
from .features import (S1_COLUMNS, S1_RADAR_GAP, S1_SCENE_COUNT, WINDOWS, _read_sensor,
                       prepare_tanks, radar_histories, radar_scene_counts, radar_window_features, sar_features)
from .metrics import coverage_metrics
from .progress import ROOT, progress, project_lock, write_json
from .registry import DEFAULT_REGISTRY, load_registry
from .sentinel_checkpoints import _sha_file, extraction_receipt_path
from .splits import WEEK
from .train_models import FUSED, LEVEL, MATRIX, PRED_LEVEL, PRED_WOW, WOW, _evaluate

LAYOVER_ABLATION = "reports/s2_m3_layover_ablation.json"


def _with_radar(matrix, tanks, observations):
    weights = tanks.weight_bbl
    total = weights.sum()
    histories = radar_histories(sar_features(observations, tanks))
    records = []
    with progress("Rebuilding weekly SAR features", total=len(matrix), unit="week", mininterval=0.2) as bar:
        for friday in pd.to_datetime(matrix[WEEK], utc=True):
            cutoff = friday + pd.Timedelta(days=1)
            row = {}
            for days in WINDOWS:
                row.update(radar_window_features(histories, cutoff, days, weights, total))
            records.append(row)
            bar.update()
    radar = pd.DataFrame(records, index=matrix.index)
    radar[S1_SCENE_COUNT] = radar_scene_counts(radar)
    radar[S1_RADAR_GAP] = radar[S1_SCENE_COUNT].eq(0)
    return pd.concat([matrix.loc[:, ~matrix.columns.str.startswith("s1_")], radar], axis=1)


def _paired_scores(baseline, adjusted):
    before = baseline.loc[baseline.model.eq(FUSED)].set_index([WEEK, "fold"])
    after = adjusted.loc[adjusted.model.eq(FUSED)].set_index([WEEK, "fold"])
    if not before.index.equals(after.index):
        raise ValueError("The mask variants have different held-out Fridays or folds.")
    common = before[S1_SCENE_COUNT].ge(1) & after[S1_SCENE_COUNT].ge(1)
    return {
        label: coverage_metrics(rows[LEVEL], rows[PRED_LEVEL], rows[WOW], rows[PRED_WOW], common.fillna(False))
        for label, rows in (("original", before), ("layover_adjusted", after))
    }


def compare(root: Path, registry_path: Path) -> dict:
    processed = root / "data/processed"
    original_path = processed / "s1_tank_observations.parquet"
    adjusted_path = processed / f"{LAYOVER_VARIANT}_tank_observations.parquet"
    with project_lock(root):
        receipts = [json.loads(extraction_receipt_path(root, variant).read_text(encoding="utf-8"))
                    for variant in ("s1", LAYOVER_VARIANT)]
        for path, receipt in zip((original_path, adjusted_path), receipts, strict=True):
            if receipt["parquet_sha256"] != _sha_file(path):
                raise ValueError(f"{path.name} differs from its extraction receipt.")
        registry_sha = _sha_file(registry_path)
        if any(receipt["registry_sha256"] != registry_sha for receipt in receipts):
            raise ValueError("Both radar masks must use this exact Stage 1 registry.")
        if receipts[0]["catalog_sha256"] != receipts[1]["catalog_sha256"]:
            raise ValueError("Both radar masks must use the same STAC catalog.")
        original, adjusted = (_read_sensor(path, S1_COLUMNS) for path in (original_path, adjusted_path))
        settings = pd.read_parquet(adjusted_path, columns=["orbit_state", "layover_incidence_source",
                                                           "layover_azimuth_source", "layover_east_m"])
        matrix_path = root / MATRIX
        matrix_sha = _sha_file(matrix_path)
        matrix = pd.read_parquet(matrix_path)
    keys = ["item_id", "tank_id"]
    if not original[keys].sort_values(keys).reset_index(drop=True).equals(
            adjusted[keys].sort_values(keys).reset_index(drop=True)):
        raise ValueError("Radar variants must contain the same scene/tank pairs. Check the extraction failures.")
    if settings.layover_east_m.notna().sum() == 0:
        raise ValueError("The adjusted observations contain no applied layover shifts.")
    geometry = settings[["orbit_state", "layover_incidence_source", "layover_azimuth_source"]].drop_duplicates()
    tanks = prepare_tanks(load_registry(registry_path))
    before, _, _, folds_before = _evaluate(_with_radar(matrix, tanks, original), 104, 26)
    after, _, _, folds_after = _evaluate(_with_radar(matrix, tanks, adjusted), 104, 26)
    fold_dates = ("train_first_friday", "train_last_friday", "test_first_friday", "test_last_friday")
    if [tuple(fold[k] for k in fold_dates) for fold in folds_before] != [
            tuple(fold[k] for k in fold_dates) for fold in folds_after]:
        raise ValueError("The variants have different walk-forward calendar splits.")
    scores = _paired_scores(before, after)
    return {
        "catalog_sha256": receipts[0]["catalog_sha256"], "registry_sha256": registry_sha,
        "matrix_sha256": matrix_sha, "scene_tank_pairs": len(original),
        "geometry_sources": geometry.to_dict("records"), "folds": len(folds_before),
        "radar_active_definition": "At least one usable pass in both mask variants.",
        "scores": {name: {metric: None if pd.isna(value) else value for metric, value in row.items()}
                   for name, row in scores.items()},
    }


def main(argv=None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY)
    args = parser.parse_args(argv)
    try:
        with project_lock(root, name="layover-ablation", blocking=False):
            receipt = compare(root, args.registry_path)
            write_json(root / LAYOVER_ABLATION, receipt)
    except (OSError, KeyError, ValueError) as exc:
        print(f"Layover comparison failed: {exc}", file=sys.stderr)
        return 1
    for variant, metrics in receipt["scores"].items():
        print(f"{variant}: R² {metrics['r2']:.6f}, MAE {metrics['mae_mmbbl']:.6f}M bbl "
              f"({metrics['oof_weeks']} held-out Fridays)")
    print(root / LAYOVER_ABLATION)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
