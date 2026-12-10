"""Strict expanding-window splits on the EIA calendar."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

WEEK = "week_ending_friday"
ONE_WEEK = pd.Timedelta(weeks=1)


def friday_dates(frame: pd.DataFrame) -> pd.Series:
    """Validate a continuous, strictly increasing sequence of Friday dates."""
    dates = pd.to_datetime(frame[WEEK], utc=True).dt.tz_localize(None)
    if (dates.empty or dates.isna().any() or not dates.eq(dates.dt.normalize()).all()
            or not dates.dt.day_of_week.eq(4).all()):
        raise ValueError(f"{WEEK} requires nonempty Friday dates at midnight UTC.")
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError(f"{WEEK} must be strictly ascending with no duplicate Fridays.")
    if not dates.diff().iloc[1:].eq(ONE_WEEK).all():
        raise ValueError(f"{WEEK} must contain consecutive Fridays.")
    return dates


def walk_forward_splits(
    frame: pd.DataFrame, *, min_train_weeks: int = 104, test_weeks: int = 26
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield positional train/test indices, including the final short test block."""
    dates = friday_dates(frame)
    if min_train_weeks < 1 or test_weeks < 1:
        raise ValueError("Training and test windows must be positive.")
    if len(dates) <= min_train_weeks:
        raise ValueError(f"Need more than {min_train_weeks} weeks for walk-forward testing. Got {len(dates)}.")

    for start in range(min_train_weeks, len(dates), test_weeks):
        train = np.arange(start)
        test = np.arange(start, min(start + test_weeks, len(dates)))
        train_dates, test_dates = dates.iloc[train], dates.iloc[test]
        assert train_dates.is_monotonic_increasing and train_dates.is_unique
        assert test_dates.is_monotonic_increasing and test_dates.is_unique
        assert train_dates.max() < test_dates.min()
        assert not np.intersect1d(train_dates, test_dates).size
        yield train, test
