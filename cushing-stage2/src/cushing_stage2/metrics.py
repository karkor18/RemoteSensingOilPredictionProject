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
