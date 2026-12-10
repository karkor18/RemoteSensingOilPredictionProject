"""Evaluate weekly crude inventory levels and builds/draws in million barrels."""

from __future__ import annotations

import numpy as np


def commodity_metrics(actual, predicted, actual_wow, predicted_wow) -> dict[str, float | int]:
    """Score aligned weeks. Positive bias means overprediction.

    MAPE excludes zero actual levels. Directional accuracy excludes flat actual
    changes and treats a flat prediction on a nonflat week as incorrect. Metrics
    without a valid denominator are NaN.
    """
    actual, predicted, actual_wow, predicted_wow = (
        np.asarray(values, dtype=float) for values in (actual, predicted, actual_wow, predicted_wow)
    )
    if actual.ndim != 1 or not actual.size or any(
        values.shape != actual.shape or not np.isfinite(values).all()
        for values in (actual, predicted, actual_wow, predicted_wow)
    ):
        raise ValueError("Commodity metrics require equally sized, nonempty, finite weekly vectors.")

    error = predicted - actual
    wow_error = predicted_wow - actual_wow
    total_squares = np.square(actual - actual.mean()).sum()
    nonzero = actual != 0
    nonflat = actual_wow != 0
    matches = np.sign(predicted_wow[nonflat]) == np.sign(actual_wow[nonflat])
    return {
        "mae_mmbbl": float(np.abs(error).mean()),
        "rmse_mmbbl": float(np.sqrt(np.square(error).mean())),
        "mape_pct": float(100 * np.abs(error[nonzero] / actual[nonzero]).mean()) if nonzero.any() else np.nan,
        "r2": float(1 - np.square(error).sum() / total_squares) if total_squares > 0 else np.nan,
        "bias_mmbbl": float(error.mean()),
        "wow_mae_mmbbl": float(np.abs(wow_error).mean()),
        "wow_rmse_mmbbl": float(np.sqrt(np.square(wow_error).mean())),
        "wow_directional_accuracy": float(matches.mean()) if nonflat.any() else np.nan,
        "wow_nonflat_weeks": int(nonflat.sum()),
        "wow_flat_weeks": int((~nonflat).sum()),
        "mape_zero_actual_weeks": int((~nonzero).sum()),
    }


def coverage_metrics(actual, predicted, actual_wow, predicted_wow, radar_active) -> dict:
    """Score one set of predictions on all Fridays and its radar-active subset."""
    weekly = tuple(np.asarray(values, dtype=float) for values in (actual, predicted, actual_wow, predicted_wow))
    all_weeks = commodity_metrics(*weekly)
    active = np.asarray(radar_active, dtype=bool)
    if active.shape != weekly[0].shape:
        raise ValueError("Radar coverage must align with the scored Fridays.")
    active_weeks = commodity_metrics(*(values[active] for values in weekly)) if active.any() else {}
    return {
        "oof_weeks": len(active),
        **all_weeks,
        "radar_active_oof_weeks": int(active.sum()),
        **{f"radar_active_{metric}": active_weeks.get(metric, np.nan) for metric in all_weeks},
    }


def ablation_table(scores) -> str:
    """Render the common report table from mappings or CSV rows."""
    rows = list(scores)
    all_n = int(rows[0]["oof_weeks"])
    active_n = int(rows[0].get("radar_active_oof_weeks") or 0)
    heading = (f"| Model | All weeks (N={all_n}) R² | MAE | MAPE (%) "
               f"| Radar-active weeks (N={active_n}) R² | MAE | MAPE (%) |")
    lines = [heading, "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        values = []
        for prefix in ("", "radar_active_"):
            for name, decimals in (("r2", 3), ("mae_mmbbl", 2), ("mape_pct", 2)):
                raw = row.get(prefix + name)
                value = float(raw) if raw not in ("", None) else np.nan
                values.append(f"{value:.{decimals}f}" if np.isfinite(value) else "—")
        lines.append("| `" + row["model"] + "` | " + " | ".join(values) + " |")
    return "\n".join(lines)
