"""Fit the satellite and EIA-lag models and estimate the latest eligible Friday."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import eia_client
from .features import LIVE_FEATURE_RECEIPT, LIVE_MATRIX, S1_RADAR_GAP, S1_SCENE_COUNT, radar_scene_counts
from .forensics import COVERAGE
from .progress import ROOT, finish_run, progress, project_lock, write_bytes
from .splits import ONE_WEEK, WEEK, friday_dates
from .train_models import FUSED, LAG, LEVEL, MATRIX, NOWCAST, PHYSICS, WOW, _lgbm_predictions, _model_inputs

EIA = "data/processed/eia_cushing_weekly.parquet"
FORECAST = "reports/s2_m4_latest_forecast.json"
RADAR_GAP_WARNING = "[WARNING: No Sentinel-1 SAR passes in trailing 14 days \u2014 degraded confidence]"


def latest_completed_friday(now: datetime) -> pd.Timestamp:
    """M2 admits Friday acquisitions strictly before Saturday 00:00 UTC."""
    last_completed_day = pd.Timestamp(now).tz_convert("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    return last_completed_day - pd.Timedelta(days=(last_completed_day.day_of_week - 4) % 7)


def forecast(root: Path, *, now: datetime, refreshed_eia: bool = False) -> dict:
    completed = latest_completed_friday(now)
    source = LIVE_MATRIX if (root / LIVE_MATRIX).is_file() else MATRIX
    matrix = pd.read_parquet(root / source).reset_index(drop=True)
    matrix[WEEK] = friday_dates(matrix)
    matrix = matrix.loc[matrix[WEEK].le(completed)].copy()
    if len(matrix) < 3:
        raise ValueError("The feature matrix needs at least three completed Fridays.")
    target = matrix.iloc[-1][WEEK]
    matrix[S1_SCENE_COUNT] = radar_scene_counts(matrix)
    matrix[S1_RADAR_GAP] = matrix[S1_SCENE_COUNT].eq(0)
    gap = matrix[S1_RADAR_GAP].iloc[-1]
    warnings = [RADAR_GAP_WARNING] if pd.notna(gap) and gap else []
    past = matrix[WEEK].lt(target)
    levels = matrix[LEVEL].astype(float).where(past, np.nan)
    latest_eia = None
    if (root / EIA).is_file():
        eia = pd.read_parquet(root / EIA)
        eia[WEEK] = friday_dates(eia)
        latest_eia = eia[WEEK].iloc[-1].date().isoformat()
        levels = matrix[WEEK].map(eia.set_index(WEEK)[LEVEL]).where(past).combine_first(levels)
    matrix[LEVEL] = levels.replace([np.inf, -np.inf], np.nan)
    matrix[LAG] = matrix[LEVEL].shift()
    matrix[WOW] = matrix[LEVEL].diff()
    lag_level = matrix[LAG].iloc[-1]
    if not np.isfinite(lag_level):
        raise ValueError(f"The nowcast requires EIA stocks for {(target - ONE_WEEK).date()}. Refresh the EIA cache.")

    inputs, start = _model_inputs(matrix)
    measurements = inputs[FUSED].filter(
        regex=r"^s1_(ascending|descending)_(vv|vh)_db_|^s2_(pad_brightness_ratio|darkening_index|sim_fill_frac)_",
    )
    if not measurements.iloc[-1].notna().any():
        message = f"No satellite inputs for {target.date()}. Update the satellite observations and rebuild the live matrix."
        raise ValueError(" ".join([*warnings, message]))
    historical = past & (matrix.index >= start) & matrix[LEVEL].notna()
    change_history = historical & matrix[WOW].notna()
    if historical.sum() < 2 or not change_history.any():
        raise ValueError("Need two labeled Fridays after both sensors first have usable data, including a weekly change.")

    fit_simulator = inputs[PHYSICS].loc[historical].filter(like="sim_fill_frac").notna().any().any()
    estimates = {}
    with progress("Fitting live Friday models", total=2, unit="fit") as bar:
        for model, rows, target_column in ((FUSED, historical, LEVEL), (NOWCAST, change_history, WOW)):
            bar.set_postfix_str(model, refresh=False)
            x = inputs[model]
            if not fit_simulator:
                x = x.loc[:, ~x.columns.str.startswith("s2_sim_")]
            prediction, columns, _ = _lgbm_predictions(x.loc[rows], x.iloc[[-1]], matrix.loc[rows, target_column])
            level = float(prediction[0] + lag_level if model == NOWCAST else prediction[0])
            if not np.isfinite(level):
                raise ValueError(f"{model} returned a nonfinite stock estimate.")
            dates = matrix.loc[rows, WEEK]
            estimates[model] = {
                "estimate_inventory_mmbbl": level,
                "estimate_wow_change_mmbbl": float(prediction[0]) if model == NOWCAST else None,
                "training_weeks": len(dates),
                "training_first_friday": dates.iloc[0].date().isoformat(),
                "training_last_friday": dates.iloc[-1].date().isoformat(),
                "features": columns,
                "eia_lag_friday": (target - ONE_WEEK).date().isoformat() if model == NOWCAST else None,
                "eia_lag_inventory_mmbbl": float(lag_level) if model == NOWCAST else None,
            }
            bar.update()

    receipt_path = root / (LIVE_FEATURE_RECEIPT if source == LIVE_MATRIX else "reports/s2_m2_feature_receipt.json")
    time_basis = None
    if receipt_path.is_file():
        time_basis = json.loads(receipt_path.read_text(encoding="utf-8")).get("time_basis")
    context = matrix.iloc[-1].reindex(COVERAGE).replace([np.inf, -np.inf], np.nan)
    return {
        "generated_utc": now.astimezone(timezone.utc).isoformat(),
        "target_friday": target.date().isoformat(),
        "latest_completed_friday": completed.date().isoformat(),
        "feature_staleness_weeks": (completed - target).days // 7,
        "feature_cutoff_utc_exclusive": (target.tz_localize("UTC") + pd.Timedelta(days=1)).isoformat(),
        "feature_matrix": source,
        "satellite_time_basis": time_basis,
        "refreshed_eia": refreshed_eia,
        "eia_cache_latest_friday": latest_eia,
        "eia_history": "Current cached values take precedence over matrix labels. Only Fridays before the target enter training.",
        "coverage": json.loads(context.to_json(double_precision=15)),
        "warnings": warnings,
        "models": estimates,
    }


def main(argv=None, *, root: Path = ROOT, now: datetime | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-eia", action="store_true", help="Update the EIA cache before fitting.")
    args = parser.parse_args(argv)
    now = now if now is not None else datetime.now(timezone.utc)
    try:
        with project_lock(root, name="m4-forecast", blocking=False):
            if args.refresh_eia:
                completed = latest_completed_friday(now).date().isoformat()
                if eia_client.main(["--end-date", completed], root=root) != 0:
                    return 1
            receipt = forecast(root, now=now, refreshed_eia=args.refresh_eia)
            write_bytes(root / FORECAST, (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode("utf-8"))
            finish_run(root, "S2-M4", completed=("forecast",))
    except (OSError, KeyError, ValueError) as exc:
        print(f"M4 forecast failed: {exc}", file=sys.stderr)
        return 1
    print(f"Friday estimate for {receipt['target_friday']} (million barrels)")
    for model, result in receipt["models"].items():
        print(f"  {model}  {result['estimate_inventory_mmbbl']:.3f}")
    for warning in receipt["warnings"]:
        print(warning, file=sys.stderr)
    if receipt["feature_staleness_weeks"]:
        print(f"Latest completed Friday: {receipt['latest_completed_friday']}. "
              f"The feature matrix is {receipt['feature_staleness_weeks']} week(s) behind.", file=sys.stderr)
    print(root / FORECAST)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
