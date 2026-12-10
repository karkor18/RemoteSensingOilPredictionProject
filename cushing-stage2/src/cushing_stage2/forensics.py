"""Break down Stage 2 held-out stock errors by season, cloud gap and inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from .features import ORBITS, S1_RADAR_GAP, S1_SCENE_COUNT, WINDOWS, radar_scene_counts
from .progress import ROOT, progress, project_lock, write_bytes
from .splits import WEEK, friday_dates
from .train_models import FUSED, LEVEL, MATRIX, NOWCAST, PRED_LEVEL, PREDICTIONS, RECEIPT

FORENSICS_JSON = "reports/s2_m4_forensics.json"
FORENSICS_CSV = "reports/s2_m4_forensics_by_regime.csv"
MODELS = (FUSED, NOWCAST)
SEASONS = ("Winter DJF", "Spring MAM", "Summer JJA", "Fall SON")
CLOUD_GAPS = ("0–7 days", ">7–14 days", ">14–28 days", ">28 days", "Unknown")
INVENTORY_REGIMES = ("Low <30M", "Mid 30–50M", "High >50M")
RADAR_REGIMES = ("Radar-active", "Radar gap", "Unknown")
CLOUD_AGE = "s2_days_since_clear_pass"
COVERAGE = (
    CLOUD_AGE,
    "s2_clear_age_known_capacity_frac",
    *(f"s2_clear_capacity_frac_{days}d" for days in WINDOWS),
    *(f"s1_{orbit}_{stat}_{days}d" for orbit in ORBITS for days in WINDOWS
      for stat in ("pass_count", "capacity_frac")),
    S1_SCENE_COUNT,
    S1_RADAR_GAP,
)
ERROR = "error_mmbbl"
ABS_ERROR = "absolute_error_mmbbl"


def load_inputs(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the M3 predictions and their original M2 coverage snapshot."""
    content = (root / MATRIX).read_bytes()
    receipt_path = root / RECEIPT
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if hashlib.sha256(content).hexdigest() != receipt["matrix_sha256"]:
            raise ValueError("The M2 matrix differs from the M3 coverage snapshot. Restore that matrix or rerun M3.")
    oof = pd.read_parquet(root / PREDICTIONS)
    oof[WEEK] = pd.to_datetime(oof[WEEK], utc=True).dt.tz_localize(None)
    return oof, pd.read_parquet(BytesIO(content))


def analyze(oof: pd.DataFrame, matrix: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Return the report, flat regime summary, and rows used for diagnostics."""
    matrix = matrix.copy()
    matrix[WEEK] = friday_dates(matrix)
    matrix[S1_SCENE_COUNT] = radar_scene_counts(matrix)
    matrix[S1_RADAR_GAP] = matrix[S1_SCENE_COUNT].eq(0)
    coverage = matrix.set_index(WEEK).reindex(columns=COVERAGE)
    rows = oof.loc[oof["model"].isin(MODELS)].copy().sort_values(WEEK)
    if len(rows["model"].unique()) != len(MODELS) or rows.duplicated(["model", WEEK]).any():
        raise ValueError("Forensics requires one OOF row per model and Friday for both fused models.")
    dates = [rows.loc[rows["model"].eq(model), WEEK].tolist() for model in MODELS]
    if dates[0] != dates[1] or not rows[WEEK].isin(coverage.index).all():
        raise ValueError("Both fused models must share OOF Fridays present in the M2 matrix.")
    if not np.isfinite(rows[[LEVEL, PRED_LEVEL]].to_numpy(dtype=float)).all():
        raise ValueError("OOF actuals and predictions must be finite.")
    if not np.array_equal(rows.loc[rows["model"].eq(FUSED), LEVEL],
                          rows.loc[rows["model"].eq(NOWCAST), LEVEL]):
        raise ValueError("The fused models have different actuals for the same Friday.")
    rows = rows.drop(columns=list(COVERAGE), errors="ignore").join(coverage, on=WEEK, validate="many_to_one")
    rows[list(COVERAGE)] = rows[list(COVERAGE)].replace([np.inf, -np.inf], np.nan)
    if rows[CLOUD_AGE].lt(0).any():
        raise ValueError("Clear-pass age cannot be negative.")
    rows["season"] = rows[WEEK].dt.month.mod(12).floordiv(3).map(dict(enumerate(SEASONS)))
    rows["cloud_gap"] = pd.cut(rows[CLOUD_AGE], [0, 7, 14, 28, np.inf], labels=CLOUD_GAPS[:-1],
                               include_lowest=True).cat.add_categories([CLOUD_GAPS[-1]]).fillna(CLOUD_GAPS[-1])
    rows["inventory_regime"] = np.select(
        [rows[LEVEL].lt(30), rows[LEVEL].gt(50)],
        [INVENTORY_REGIMES[0], INVENTORY_REGIMES[2]], default=INVENTORY_REGIMES[1],
    )
    rows["radar_coverage"] = rows[S1_RADAR_GAP].map({False: RADAR_REGIMES[0], True: RADAR_REGIMES[1]}).fillna(RADAR_REGIMES[2])
    rows[ERROR] = rows[PRED_LEVEL] - rows[LEVEL]
    rows[ABS_ERROR] = rows[ERROR].abs()
    summary = []
    misses = {}
    regimes = {"season": SEASONS, "cloud_gap": CLOUD_GAPS, "inventory_regime": INVENTORY_REGIMES,
               "radar_coverage": RADAR_REGIMES}
    with progress("Summarizing OOF errors", total=len(MODELS) * (len(regimes) + 1), unit="group") as bar:
        for model in MODELS:
            model_rows = rows.loc[rows["model"].eq(model)]
            for dimension, labels in regimes.items():
                for label in labels:
                    errors = model_rows.loc[model_rows[dimension].eq(label), ERROR]
                    summary.append({
                        "model": model, "dimension": dimension, "regime": label, "weeks": len(errors),
                        "mae_mmbbl": float(errors.abs().mean()) if len(errors) else None,
                        "rmse_mmbbl": float(np.sqrt(errors.pow(2).mean())) if len(errors) else None,
                        "bias_mmbbl": float(errors.mean()) if len(errors) else None,
                    })
                bar.update()
            worst = model_rows.sort_values([ABS_ERROR, WEEK], ascending=[False, True]).head(10)
            fields = [WEEK, "fold", LEVEL, PRED_LEVEL, ERROR, ABS_ERROR, *regimes, *COVERAGE]
            worst = worst.reindex(columns=fields).assign(**{WEEK: worst[WEEK].dt.strftime("%Y-%m-%d")})
            misses[model] = json.loads(worst.to_json(orient="records", double_precision=15))
            bar.update()
    return {
        "oof_predictions": PREDICTIONS,
        "coverage_matrix": MATRIX,
        "first_friday": rows[WEEK].min().date().isoformat(),
        "last_friday": rows[WEEK].max().date().isoformat(),
        "fridays_per_model": len(dates[0]),
        "residual_definition": "Predicted minus actual in million barrels. Positive means overprediction.",
        "cloud_gap_definition": "Capacity-weighted age of the last clear Sentinel-2 pass. Unknown ages form their own group.",
        "regime_summary": summary,
        "largest_absolute_misses": misses,
    }, pd.DataFrame(summary), rows


def forensics_outputs(report: dict, summary: pd.DataFrame) -> dict[str, bytes]:
    return {
        FORENSICS_JSON: (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"),
        FORENSICS_CSV: summary.to_csv(index=False).encode("utf-8"),
    }


def write_outputs(root: Path, files: dict[str, bytes]) -> None:
    """Publish a report bundle and restore its prior files if a write fails."""
    previous = {name: (root / name).read_bytes() if (root / name).is_file() else None for name in files}
    published = []
    with progress("Publishing M4 outputs", total=len(files), unit="file") as bar:
        try:
            for name, data in files.items():
                write_bytes(root / name, data)
                published.append(name)
                bar.update()
        except (OSError, KeyboardInterrupt):
            for name in reversed(published):
                destination, content = root / name, previous[name]
                if content is None:
                    destination.unlink()
                else:
                    write_bytes(destination, content)
            raise


def main(argv=None, *, root: Path = ROOT) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    try:
        with project_lock(root, name="m4-publication", blocking=False):
            report, summary, _ = analyze(*load_inputs(root))
            outputs = forensics_outputs(report, summary)
            write_outputs(root, outputs)
    except (OSError, KeyError, ValueError) as exc:
        print(f"M4 forensics failed: {exc}", file=sys.stderr)
        return 1
    for name in outputs:
        print(root / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
