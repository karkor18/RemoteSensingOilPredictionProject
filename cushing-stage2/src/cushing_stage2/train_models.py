"""Train and score the S2-M3 ablation on a shared set of held-out Fridays."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import OPTICAL, ORBITS, S1_RADAR_GAP, S1_SCENE_COUNT, SAR_FEATURES, SIM, WINDOWS, radar_scene_counts
from .metrics import ablation_table, coverage_metrics
from .progress import ROOT, finish_run, progress, project_lock, write_bytes
from .splits import WEEK, friday_dates, walk_forward_splits

LEVEL = "inventory_mmbbl"
WOW = "wow_change_mmbbl"
LAG = "lag_inventory_mmbbl"
PRED_LEVEL = "pred_inventory_mmbbl"
PRED_WOW = "pred_wow_change_mmbbl"
PERSISTENCE = "naive_persistence"
CALENDAR = "calendar_only_lgbm"
PHYSICS = "physics_linear"
S2 = "s2_only_lgbm"
FUSED = "fused_s1_s2_lgbm"
NOWCAST = "fused_s1_s2_nowcast_lgbm"
MODELS = (PERSISTENCE, CALENDAR, PHYSICS, S2, "s1_only_lgbm", FUSED, NOWCAST)
SCALAR_MODELS = {model: f"{model}_scalar" for model in (PHYSICS, S2, FUSED)}
MATRIX = "data/processed/weekly_feature_matrix.parquet"
SCORES = "reports/s2_m3_ablation_table.csv"
PREDICTIONS = "data/processed/s2_m3_oof_predictions.parquet"
IMPORTANCE = "reports/s2_m3_feature_importance.csv"
RECEIPT = "reports/s2_m3_ablation_receipt.json"


def _model_inputs(matrix: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], int]:
    """Allow only the satellite and coverage columns defined by M2."""
    optical = [f"s2_{name}_{days}d" for days in WINDOWS for name in OPTICAL if name not in SIM]
    s2 = [*optical, *(f"s2_clear_capacity_frac_{days}d" for days in WINDOWS),
          "s2_days_since_clear_pass", "s2_clear_age_known_capacity_frac"]
    s1 = [f"s1_{orbit}_{name}_{days}d" for orbit in ORBITS for days in WINDOWS
          for name in (*SAR_FEATURES, "pass_count", "capacity_frac")]
    sim = [f"s2_{name}_{days}d" for days in WINDOWS for name in (*SIM, "sim_capacity_frac")]
    signals = matrix.loc[:, [name for name in (*s2, *s1, *sim) if name in matrix]].astype(float)
    signals = signals.replace([np.inf, -np.inf], np.nan)
    optical_measurements = [name for name in (*optical, *sim)
                            if name.startswith(("s2_pad_brightness_ratio_", "s2_darkening_", "s2_sim_fill_frac_"))]
    radar_measurements = [f"s1_{orbit}_{pol}_db_{days}d" for orbit in ORBITS
                          for pol in ("vv", "vh") for days in WINDOWS]
    first = []
    for sensor, names in (("Sentinel-2", optical_measurements), ("Sentinel-1", radar_measurements)):
        observed = signals.reindex(columns=names).notna().any(axis=1).to_numpy().nonzero()[0]
        if not observed.size:
            raise ValueError(f"No usable {sensor} measurements in the S2-M2 matrix.")
        first.append(int(observed[0]))

    calendar_phase = 2 * np.pi * (matrix[WEEK].dt.day_of_year - 1) / 365.2425
    calendar = pd.DataFrame({"calendar_year_sin": np.sin(calendar_phase), "calendar_year_cos": np.cos(calendar_phase)})
    optical_inputs = signals.loc[:, signals.columns.isin([*s2, *sim])]
    radar_inputs = signals.loc[:, signals.columns.isin(s1)]
    physics = signals.loc[:, signals.columns.str.startswith(("s2_sim_fill_frac_", "s2_darkening_index_"))]
    return {
        CALENDAR: calendar,
        PHYSICS: physics,
        S2: pd.concat([optical_inputs, calendar], axis=1),
        "s1_only_lgbm": pd.concat([radar_inputs, calendar], axis=1),
        FUSED: pd.concat([signals, calendar], axis=1),
        NOWCAST: pd.concat([matrix[[LAG]], signals.diff().add_suffix("_wow")], axis=1),
    }, max(first)


def _physics_predictions(train, test, level):
    """Prefer a fitted simulator signal and use the optical proxy where it is missing."""
    predictions = pd.Series(float(level.mean()), index=test.index)
    source = pd.Series("training_mean", index=test.index)
    used = []
    for label, prefix in (("optical_darkening", "s2_darkening_index_"), ("sim_fill_frac", "s2_sim_fill_frac_")):
        columns = [name for name in train if name.startswith(prefix) and train[name].notna().any()]
        if columns:
            fit_rows = train[columns].notna().any(axis=1)
            predict_rows = test[columns].notna().any(axis=1)
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
            model.fit(train.loc[fit_rows, columns], level.loc[fit_rows])
            if predict_rows.any():
                predictions.loc[predict_rows] = model.predict(test.loc[predict_rows, columns])
                source.loc[predict_rows] = label
            used.extend(columns)
    return predictions.to_numpy(), used, source.value_counts().to_dict()


def _lgbm_predictions(train, test, target):
    columns = train.columns[train.notna().any()].tolist()
    model = LGBMRegressor(n_estimators=100, n_jobs=1, random_state=0, verbosity=-1,
                         deterministic=True, force_col_wise=True, importance_type="gain")
    model.fit(train[columns], target)
    gain = dict(zip(columns, model.feature_importances_.astype(float)))
    return model.predict(test[columns]), columns, gain


def _evaluate(matrix: pd.DataFrame, min_train_weeks: int, test_weeks: int):
    matrix = matrix.reset_index(drop=True)
    matrix[WEEK] = friday_dates(matrix)
    matrix[[LEVEL, WOW]] = matrix[[LEVEL, WOW]].astype(float)
    if not np.isfinite(matrix[LEVEL]).all() or not np.isfinite(matrix[WOW].iloc[1:]).all():
        raise ValueError("The weekly matrix requires finite EIA levels and changes after the first Friday.")
    # The calendar check guarantees a shift of one row is exactly seven days.
    matrix[LAG] = matrix[LEVEL].shift(1)
    matrix[S1_SCENE_COUNT] = radar_scene_counts(matrix)
    matrix[S1_RADAR_GAP] = matrix[S1_SCENE_COUNT].eq(0)
    inputs, start = _model_inputs(matrix)
    models = list(MODELS)
    if inputs[PHYSICS].filter(like="sim_fill_frac").notna().any().any():
        for model, baseline in SCALAR_MODELS.items():
            inputs[baseline] = inputs[model].loc[:, ~inputs[model].columns.str.startswith("s2_sim_")]
            models.insert(models.index(model), baseline)
    folds = list(walk_forward_splits(matrix.iloc[start:], min_train_weeks=min_train_weeks, test_weeks=test_weeks))
    details = []
    predictions = []
    gains = {model: [] for model in (FUSED, NOWCAST)}
    with progress("S2-M3 walk-forward ablation", total=len(folds) * len(models), unit="fit", mininterval=0.1) as bar:
        for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
            train_idx, test_idx = train_idx + start, test_idx + start
            train, test = matrix.iloc[train_idx], matrix.iloc[test_idx]
            previous_level = test[LAG].to_numpy()
            has_simulator = inputs[PHYSICS].iloc[train_idx].filter(like="sim_fill_frac").notna().any().any()
            fold = {
                "fold": fold_id,
                "train_first_friday": train[WEEK].iloc[0].date().isoformat(),
                "train_last_friday": train[WEEK].iloc[-1].date().isoformat(),
                "test_first_friday": test[WEEK].iloc[0].date().isoformat(),
                "test_last_friday": test[WEEK].iloc[-1].date().isoformat(),
                "train_weeks": len(train),
                "test_weeks": len(test),
                "features": {},
            }
            for model in models:
                bar.set_postfix_str(f"fold {fold_id}/{len(folds)} {model}", refresh=False)
                if model == PERSISTENCE:
                    level = previous_level
                    columns = [LAG]
                elif model in (PHYSICS, SCALAR_MODELS[PHYSICS]):
                    x = inputs[model]
                    level, columns, counts = _physics_predictions(x.iloc[train_idx], x.iloc[test_idx], train[LEVEL])
                    count_key = "physics_prediction_counts" if model == PHYSICS else "physics_scalar_prediction_counts"
                    fold[count_key] = counts
                else:
                    target = train[LEVEL]
                    x = inputs[model]
                    x_train = x.iloc[train_idx]
                    if model in (S2, FUSED, NOWCAST) and not has_simulator:
                        x_train = x_train.loc[:, ~x_train.columns.str.startswith("s2_sim_")]
                    if model == NOWCAST:
                        usable = train[LAG].notna()
                        x_train = x_train.loc[usable]
                        target = train.loc[usable, WOW]
                    prediction, columns, gain = _lgbm_predictions(x_train, x.iloc[test_idx], target)
                    if model in gains:
                        gains[model].append(gain)
                    level = previous_level + prediction if model == NOWCAST else prediction
                wow = prediction if model == NOWCAST else level - previous_level
                fold["features"][model] = columns
                predictions.append(test[[WEEK, LEVEL, WOW, LAG, S1_SCENE_COUNT, S1_RADAR_GAP]].assign(
                    model=model, fold=fold_id, **{PRED_LEVEL: level, PRED_WOW: wow}
                ))
                bar.update()
            details.append(fold)

    oof = pd.concat(predictions, ignore_index=True)
    scores = []
    for model, group in oof.groupby("model", sort=False):
        metrics = coverage_metrics(group[LEVEL], group[PRED_LEVEL], group[WOW], group[PRED_WOW],
                                   group[S1_SCENE_COUNT].ge(1).fillna(False))
        scores.append({"model": model, **metrics})

    importance = []
    for model, fold_gains in gains.items():
        by_fold = pd.DataFrame(fold_gains)
        for feature, mean_gain in by_fold.fillna(0).mean().sort_values(ascending=False, kind="stable").items():
            importance.append({"model": model, "feature": feature, "mean_gain": mean_gain,
                               "folds_with_feature": int(by_fold[feature].count())})
    return oof, scores, pd.DataFrame(importance), details


def train_models(root: Path, *, min_train_weeks: int = 104, test_weeks: int = 26) -> dict:
    """Read the M2 matrix, evaluate all models, and publish the M3 artifacts."""
    content = (root / MATRIX).read_bytes()
    oof, scores, importance, folds = _evaluate(pd.read_parquet(BytesIO(content)), min_train_weeks, test_weeks)
    files = {
        SCORES: pd.DataFrame(scores).to_csv(index=False).encode("utf-8"),
        PREDICTIONS: oof.to_parquet(index=False),
        IMPORTANCE: importance.to_csv(index=False).encode("utf-8"),
    }
    receipt = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "matrix": MATRIX,
        "matrix_sha256": hashlib.sha256(content).hexdigest(),
        "common_sensor_start_friday": folds[0]["train_first_friday"],
        "min_train_weeks": min_train_weeks,
        "test_weeks_per_full_fold": test_weeks,
        "folds": folds,
        "eia_history": "Exact prior-Friday stock from the M2 snapshot. Historical EIA vintages are unavailable.",
        "directional_accuracy": "Fraction on nonflat actual weeks. Level models use prediction minus prior stock.",
        "radar_active_definition": "At least one usable Sentinel-1 pass across both orbits in the trailing 14 days. The subset reuses the all-week held-out predictions.",
        "radar_unknown_oof_weeks": int(oof.loc[oof.model.eq(FUSED), S1_SCENE_COUNT].isna().sum()),
        "scalar_baselines": {model: baseline for model, baseline in SCALAR_MODELS.items()
                             if baseline in folds[0]["features"]},
        "feature_importance": "Mean total split gain over all folds, with zero for a feature absent from a fold.",
        "metrics": [{key: None if pd.isna(value) else value for key, value in row.items()} for row in scores],
        "outputs": {path: hashlib.sha256(data).hexdigest() for path, data in files.items()},
    }
    files[RECEIPT] = (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with progress("Publishing M3 outputs", total=len(files), unit="file") as bar, project_lock(root):
        previous = {name: (root / name).read_bytes() if (root / name).exists() else None for name in files}
        written = []
        try:
            for name, data in files.items():
                write_bytes(root / name, data)
                written.append(name)
                bar.update()
        except (OSError, KeyboardInterrupt):
            for name in reversed(written):
                if previous[name] is None:
                    (root / name).unlink()
                else:
                    write_bytes(root / name, previous[name])
            raise
    return receipt


def main(argv=None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-train-weeks", type=int, default=104)
    parser.add_argument("--test-weeks", type=int, choices=(26, 52), default=26)
    args = parser.parse_args(argv)
    if args.min_train_weeks < 104:
        parser.error("--min-train-weeks must be at least 104.")
    try:
        with project_lock(root, name="m3-models", blocking=False):
            receipt = train_models(root, min_train_weeks=args.min_train_weeks, test_weeks=args.test_weeks)
            finish_run(root, "S2-M3", completed=("baselines", "backtests"))
    except (OSError, KeyError, ValueError) as exc:
        print(f"M3 ablation failed: {exc}", file=sys.stderr)
        return 1
    print(ablation_table(receipt["metrics"]))
    for path in (*receipt["outputs"], RECEIPT):
        print(root / path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
