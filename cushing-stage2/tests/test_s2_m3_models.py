import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from cushing_stage2 import train_models as m3
from cushing_stage2.metrics import commodity_metrics
from cushing_stage2.splits import WEEK, walk_forward_splits


@pytest.fixture
def weekly_feature_matrix():
    week = np.arange(200, dtype=float)
    seasonal = np.sin(2 * np.pi * week / 52)
    short = np.cos(week / 6)
    level = pd.Series(37 + 3 * seasonal + 0.8 * short)
    return pd.DataFrame({
        WEEK: pd.date_range("2019-01-04", periods=len(week), freq="W-FRI"),
        m3.LEVEL: level,
        m3.WOW: level.diff(),
        "inventory_kbbl": 1000 * level,
        "wow_direction": np.sign(level.diff()),
        "s2_inventory_mmbbl": level,  # Unknown columns must never become features.
        "s2_darkening_index_7d": 0.4 - 0.12 * seasonal - 0.05 * short,
        "s2_darkening_index_14d": 0.4 - 0.11 * seasonal,
        "s2_solar_elevation_deg_7d": 40 + 20 * np.cos(2 * np.pi * week / 52),
        "s2_clear_capacity_frac_7d": 0.65 + 0.2 * short,
        "s2_sim_fill_frac_7d": np.nan,
        "s2_sim_fill_frac_14d": np.nan,
        "s2_sim_r2_7d": np.nan,
        "s2_sim_capacity_frac_7d": 0.0,
        "s1_ascending_vv_db_7d": -11 + seasonal + 0.3 * short,
        "s1_descending_vh_db_14d": -20 + 1.5 * seasonal,
        "s1_descending_capacity_frac_14d": 0.8 + 0.2 * short,
        "s1_ascending_pass_count_14d": np.where(week % 7 == 0, 0, 2),
        "s1_descending_pass_count_14d": np.where(week % 5 == 0, 1, 0),
    })


@pytest.mark.parametrize(("test_weeks", "expected"), [(26, [26, 26, 26, 18]), (52, [52, 44])])
def test_walk_forward_covers_all_held_out_fridays(weekly_feature_matrix, test_weeks, expected):
    frame = weekly_feature_matrix
    folds = list(walk_forward_splits(frame, test_weeks=test_weeks))
    assert [len(test) for _, test in folds] == expected
    assert [len(train) for train, _ in folds] == list(range(104, 200, test_weeks))
    np.testing.assert_array_equal(np.concatenate([test for _, test in folds]), np.arange(104, 200))
    for train, test in folds:
        train_dates, test_dates = frame.iloc[train][WEEK], frame.iloc[test][WEEK]
        assert train_dates.max() < test_dates.min()
        assert not set(train_dates) & set(test_dates)
        assert train_dates.is_monotonic_increasing and train_dates.is_unique
        assert test_dates.is_monotonic_increasing and test_dates.is_unique


def test_walk_forward_rejects_bad_calendar(weekly_feature_matrix):
    frame = weekly_feature_matrix
    with pytest.raises(ValueError, match="strictly ascending"):
        list(walk_forward_splits(frame.iloc[::-1]))
    with pytest.raises(ValueError, match="no duplicate Fridays"):
        list(walk_forward_splits(pd.concat([frame.iloc[:1], frame])))
    with pytest.raises(ValueError, match="consecutive Fridays"):
        list(walk_forward_splits(frame.drop(index=15)))
    with pytest.raises(ValueError, match="Need more than 104 weeks"):
        list(walk_forward_splits(frame.iloc[:104]))


def test_commodity_metrics_hand_calculation():
    metrics = commodity_metrics([20, 25, 20, 25], [22, 25, 18, 20], [4, -5, 0, 5], [2, -1, 3, 0])
    assert metrics["mae_mmbbl"] == 9 / 4
    assert metrics["rmse_mmbbl"] == pytest.approx(np.sqrt(33 / 4))
    assert metrics["mape_pct"] == pytest.approx(10)
    assert metrics["r2"] == pytest.approx(1 - 33 / 25)
    assert metrics["bias_mmbbl"] == -5 / 4
    assert metrics["wow_directional_accuracy"] == 2 / 3
    assert metrics["wow_nonflat_weeks"] == 3
    assert metrics["wow_flat_weeks"] == 1

    flat = commodity_metrics([0, 0], [0, 1], [0, 0], [0, 1])
    assert flat["mape_zero_actual_weeks"] == 2
    assert np.isnan(flat["mape_pct"])
    assert np.isnan(flat["r2"])
    assert np.isnan(flat["wow_directional_accuracy"])


@pytest.mark.parametrize("with_patches", [False, True], ids=["no-patches", "mixed-patches"])
def test_ablation_cli_and_artifacts(tmp_path, capsys, weekly_feature_matrix, with_patches):
    frame = weekly_feature_matrix
    start = 0
    if with_patches:
        start = 4
        frame.loc[:start - 1, ["s1_ascending_vv_db_7d", "s1_descending_vh_db_14d"]] = np.nan
        patch_rows = frame.index % 3 == 0
        frame.loc[patch_rows, "s2_sim_fill_frac_7d"] = 1 - frame.loc[patch_rows, "s2_darkening_index_7d"]
        frame.loc[patch_rows, "s2_sim_capacity_frac_7d"] = 0.4

    matrix_path = tmp_path / m3.MATRIX
    matrix_path.parent.mkdir(parents=True)
    matrix_path.write_bytes(frame.to_parquet(index=False))
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest = {"milestones": {"S2-M3": {"title": "Forecast Ablation", "tasks": {
        name: {"label": name, "complete": False} for name in ("baselines", "backtests")
    }}}}
    (reports / "stage2_progress.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert m3.main([], root=tmp_path) == 0
    captured = capsys.readouterr()
    assert "S2-M3 Forecast Ablation [##] 2/2 tasks (100%)" in captured.out
    assert "Stage 2 Project [##########] 1/1 milestones (100%)" in captured.out
    assert ("40/40" if with_patches else "28/28") in captured.err
    scores = pd.read_csv(tmp_path / m3.SCORES)
    oof = pd.read_parquet(tmp_path / m3.PREDICTIONS)
    importance = pd.read_csv(tmp_path / m3.IMPORTANCE)
    receipt = json.loads((tmp_path / m3.RECEIPT).read_text(encoding="utf-8"))
    assert receipt["matrix_sha256"] == hashlib.sha256(matrix_path.read_bytes()).hexdigest()
    assert set(receipt["outputs"]) == {m3.SCORES, m3.PREDICTIONS, m3.IMPORTANCE}
    for path, checksum in receipt["outputs"].items():
        assert checksum == hashlib.sha256((tmp_path / path).read_bytes()).hexdigest()
    assert receipt["common_sensor_start_friday"] == frame.loc[start, WEEK].date().isoformat()
    assert [fold["test_weeks"] for fold in receipt["folds"]] == [26, 26, 26, 18 - start]

    scalar = m3.SCALAR_MODELS if with_patches else {}
    assert set(scores.model) == {*m3.MODELS, *scalar.values()}
    assert receipt["scalar_baselines"] == scalar
    assert set(scores.oof_weeks) == {96 - start}
    assert np.isfinite(scores.drop(columns="model").to_numpy()).all()
    assert scores.wow_directional_accuracy.between(0, 1).all()
    assert len(oof) == (96 - start) * (len(m3.MODELS) + len(scalar))
    assert not oof.duplicated(["model", WEEK]).any()
    assert np.isfinite(oof[[m3.PRED_LEVEL, m3.PRED_WOW]].to_numpy()).all()
    expected = frame.assign(previous=frame[m3.LEVEL].shift(1)).iloc[start + 104:].set_index(WEEK)
    expected_count = expected.s1_ascending_pass_count_14d + expected.s1_descending_pass_count_14d
    assert set(scores.radar_active_oof_weeks) == {expected_count.gt(0).sum()}
    assert receipt["radar_unknown_oof_weeks"] == 0
    for _, rows in oof.groupby("model"):
        pd.testing.assert_index_equal(pd.DatetimeIndex(rows[WEEK]), expected.index)
        np.testing.assert_array_equal(rows[m3.LAG], expected.previous)
        np.testing.assert_array_equal(rows[m3.S1_SCENE_COUNT], expected_count)
        np.testing.assert_array_equal(rows[m3.S1_RADAR_GAP], expected_count.eq(0))
        active = rows.loc[rows[m3.S1_SCENE_COUNT].ge(1)]
        score = scores.loc[scores.model.eq(rows.model.iloc[0])].iloc[0]
        assert score.radar_active_mae_mmbbl == pytest.approx((active[m3.PRED_LEVEL] - active[m3.LEVEL]).abs().mean())
    persistence = oof.loc[oof.model.eq(m3.PERSISTENCE)]
    np.testing.assert_array_equal(persistence[m3.PRED_LEVEL], expected.previous)
    assert persistence[m3.PRED_LEVEL].ne(persistence[m3.LEVEL]).all()
    assert persistence[m3.PRED_WOW].eq(0).all()
    nowcast = oof.loc[oof.model.eq(m3.NOWCAST)]
    np.testing.assert_array_equal(nowcast[m3.PRED_LEVEL], nowcast[m3.LAG] + nowcast[m3.PRED_WOW])

    assert set(importance.model) == {m3.FUSED, m3.NOWCAST}
    assert np.isfinite(importance.mean_gain).all()
    assert importance.mean_gain.ge(0).all()
    for fold in receipt["folds"]:
        columns = fold["features"]
        assert columns[m3.CALENDAR] == ["calendar_year_sin", "calendar_year_cos"]
        assert all(name.startswith(("s2_", "calendar_")) for name in columns[m3.S2])
        assert ("s2_sim_fill_frac_7d" in columns[m3.S2]) == with_patches
        assert all("s2_sim_" not in name for model in scalar.values() for name in columns[model])
        assert all(name.startswith(("s1_", "calendar_")) for name in columns["s1_only_lgbm"])
        assert all(name.startswith(("s1_", "s2_", "calendar_")) for name in columns[m3.FUSED])
        assert not any("inventory" in name for name in columns[m3.FUSED])
        assert m3.LAG in columns[m3.NOWCAST]
        assert all(name.endswith("_wow") for name in columns[m3.NOWCAST] if name != m3.LAG)
        counts = fold["physics_prediction_counts"]
        assert sum(counts.values()) == fold["test_weeks"]
        assert counts["optical_darkening"] > 0
        assert ("sim_fill_frac" in counts) == with_patches
        assert ("s2_sim_fill_frac_7d" in columns[m3.FUSED]) == with_patches
        assert "s2_inventory_mmbbl" not in columns["s2_only_lgbm"]
