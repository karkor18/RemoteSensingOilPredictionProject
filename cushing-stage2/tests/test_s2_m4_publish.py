import json
import struct
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from cushing_stage2 import forensics, live_forecast, publish_stage2
from cushing_stage2.features import LIVE_MATRIX, S1_RADAR_GAP, S1_SCENE_COUNT, radar_scene_counts
from cushing_stage2.metrics import coverage_metrics
from cushing_stage2.splits import WEEK
from cushing_stage2.train_models import (
    FUSED, IMPORTANCE, LAG, LEVEL, MATRIX, MODELS, NOWCAST, PRED_LEVEL, PRED_WOW, PREDICTIONS,
    SCALAR_MODELS, SCORES, WOW,
)


@pytest.fixture
def milestone(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    milestones = {
        f"S2-M{number}": {"title": "Complete", "tasks": {"work": {"label": "Work", "complete": True}}}
        for number in range(4)
    }
    milestones["S2-M4"] = {"title": "Forecast Publication", "tasks": {
        key: {"label": key, "complete": False} for key in ("forecast", "report")
    }}
    (reports / "stage2_progress.json").write_text(json.dumps({"milestones": milestones}), encoding="utf-8")
    return tmp_path


@pytest.fixture
def stage2(milestone):
    week = np.arange(80)
    levels = pd.Series(np.resize([27., 30., 50., 59.], len(week)) + week // 16)
    matrix = pd.DataFrame({
        WEEK: pd.date_range("2024-01-05", periods=len(week), freq="W-FRI"),
        LEVEL: levels,
        WOW: levels.diff(),
        forensics.CLOUD_AGE: np.resize([7., 14., 28., 29., np.nan, 0.], len(week)),
        "s1_ascending_vh_db_14d": -22 + np.cos(week / 8),
        "s2_darkening_index_7d": 0.1 + np.sin(week / 8) / 10,
        "s1_ascending_pass_count_14d": 3,
        "s1_descending_pass_count_14d": 0,
        "s1_ascending_capacity_frac_14d": 0.92,
        "s2_clear_capacity_frac_14d": 0.64,
    })
    (milestone / MATRIX).parent.mkdir(parents=True)
    matrix.to_parquet(milestone / MATRIX, index=False)

    heldout = matrix[[WEEK, LEVEL, WOW]].iloc[1:].copy()
    predictions = []
    scores = []
    for number, model in enumerate(MODELS):
        error = np.resize([1., -1., 2., -3., 3., -2.], len(heldout)) * (number + 1) / 2
        prediction = heldout.assign(model=model, fold=np.where(heldout.index < 40, 1, 2),
                                    **{PRED_LEVEL: heldout[LEVEL] + error, PRED_WOW: heldout[WOW] + error})
        predictions.append(prediction)
        scores.append({"model": model, **coverage_metrics(
            prediction[LEVEL], prediction[PRED_LEVEL], prediction[WOW], prediction[PRED_WOW],
            radar_scene_counts(matrix).loc[heldout.index].ge(1),
        )})
    pd.concat(predictions).to_parquet(milestone / PREDICTIONS, index=False)
    pd.DataFrame(scores).to_csv(milestone / SCORES, index=False)
    pd.DataFrame({
        "model": FUSED,
        "feature": [publish_stage2.RIM_VH, *(f"s1_ascending_vh_db_{i}d" for i in range(11))],
        "mean_gain": [90, *range(11, 0, -1)],
        "folds_with_feature": 2,
    }).to_csv(milestone / IMPORTANCE, index=False)
    return milestone, matrix


def test_forensics_regimes_and_miss_context(stage2):
    root, _ = stage2
    assert forensics.main([], root=root) == 0
    report = json.loads((root / forensics.FORENSICS_JSON).read_text(encoding="utf-8"))
    summary = pd.read_csv(root / forensics.FORENSICS_CSV)
    assert report["fridays_per_model"] == 79
    assert summary.groupby(["model", "dimension"]).weeks.sum().eq(79).all()
    assert set(summary.regime) == set(forensics.SEASONS + forensics.CLOUD_GAPS + forensics.INVENTORY_REGIMES
                                      + forensics.RADAR_REGIMES)
    group = summary.query("model == @FUSED and regime == 'Unknown'").iloc[0]
    assert group.mae_mmbbl == 9
    assert group.bias_mmbbl == -9
    misses = report["largest_absolute_misses"][FUSED]
    assert len(misses) == 10
    assert misses[0][WEEK] == "2024-02-02"
    assert misses[0][forensics.ABS_ERROR] == 9
    assert misses[0][forensics.CLOUD_AGE] is None
    assert misses[0]["s1_ascending_pass_count_14d"] == 3
    assert misses[0]["s1_ascending_capacity_frac_14d"] == 0.92
    assert misses[0]["s1_descending_pass_count_14d"] == 0
    assert misses[0][S1_SCENE_COUNT] == 3 and misses[0][S1_RADAR_GAP] is False
    _, _, joined = forensics.analyze(*forensics.load_inputs(root))
    assert joined.loc[joined[LEVEL].isin([30., 50.]), "inventory_regime"].eq("Mid 30–50M").all()
    assert joined.loc[joined[forensics.CLOUD_AGE].eq(14.), "cloud_gap"].eq(">7–14 days").all()


def _png_metadata(path):
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack_from(">II", data, 16)
    offset = 8
    while offset + 12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, offset)
        if kind == b"pHYs":
            x_density, y_density, unit = struct.unpack_from(">IIB", data, offset + 8)
            assert unit == 1
            return width, height, x_density, y_density, len(data)
        offset += 12 + length
    pytest.fail("PNG has no pixel density metadata.")


def test_publish_includes_matched_scalar_baselines_and_shadow_demo(stage2, monkeypatch):
    root, _ = stage2
    oof = pd.read_parquet(root / PREDICTIONS)
    scores = pd.read_csv(root / SCORES)
    for name, baseline in SCALAR_MODELS.items():
        oof = pd.concat([oof, oof.loc[oof.model.eq(name)].assign(model=baseline)])
        scores = pd.concat([scores, scores.loc[scores.model.eq(name)].assign(model=baseline)])
    oof.to_parquet(root / PREDICTIONS, index=False)
    scores.to_csv(root / SCORES, index=False)
    demo = root / publish_stage2.DEMO_FIGURE
    demo.parent.mkdir(parents=True)
    demo.touch()
    monkeypatch.setattr(publish_stage2, "_render", lambda *_: b"fixture")

    assert publish_stage2.main([], root=root) == 0
    report = (root / publish_stage2.REPORT).read_text(encoding="utf-8")
    assert "Radar-active weeks (N=79)" in report
    assert "calendar_only_lgbm" in report
    assert all(f"`{baseline}`" in report for baseline in SCALAR_MODELS.values())
    assert f"(figures/{demo.name})" in report


def test_publish_live_and_project_progress(stage2, capsys):
    root, matrix = stage2
    assert publish_stage2.main([], root=root) == 0
    published = capsys.readouterr()
    assert "4/4" in published.err
    assert "4/5 milestones (80%)" in published.out
    report = (root / publish_stage2.REPORT).read_text(encoding="utf-8")
    for name in publish_stage2.FIGURES:
        width, height, x_density, y_density, size = _png_metadata(root / "reports/figures" / name)
        assert width >= 3000 and height >= 1200 and size > 10_000
        assert x_density * 0.0254 == pytest.approx(300, abs=0.01)
        assert y_density == x_density
        assert f"(figures/{name})" in report

    target = matrix[WEEK].iloc[-1] + pd.Timedelta(weeks=1)
    future = matrix.iloc[[-1]].assign(**{WEEK: [target], LEVEL: [np.nan], WOW: [np.nan],
                                        "s1_ascending_pass_count_14d": 0, "s1_ascending_vh_db_14d": np.nan})
    pd.concat([matrix, future]).to_parquet(root / LIVE_MATRIX, index=False)
    now = (target + pd.Timedelta(days=1)).to_pydatetime().replace(tzinfo=timezone.utc)
    assert live_forecast.main([], root=root, now=now) == 0
    receipt = json.loads((root / live_forecast.FORECAST).read_text(encoding="utf-8"))
    assert receipt["coverage"][S1_SCENE_COUNT] == 0
    assert receipt["coverage"][S1_RADAR_GAP] is True
    assert receipt["warnings"] == [live_forecast.RADAR_GAP_WARNING]
    assert receipt["target_friday"] == receipt["latest_completed_friday"] == target.date().isoformat()
    assert receipt["feature_staleness_weeks"] == 0
    assert receipt["feature_matrix"] == LIVE_MATRIX
    assert set(receipt["models"]) == {FUSED, NOWCAST}
    fused, nowcast = receipt["models"][FUSED], receipt["models"][NOWCAST]
    assert fused["training_weeks"] == len(matrix)
    assert nowcast["training_weeks"] == len(matrix) - 1
    assert LAG not in fused["features"] and LAG in nowcast["features"]
    assert fused["eia_lag_inventory_mmbbl"] is None
    assert nowcast["eia_lag_inventory_mmbbl"] == matrix[LEVEL].iloc[-1]
    assert fused["training_last_friday"] < receipt["target_friday"]
    assert nowcast["estimate_inventory_mmbbl"] == pytest.approx(
        nowcast["eia_lag_inventory_mmbbl"] + nowcast["estimate_wow_change_mmbbl"])
    captured = capsys.readouterr()
    assert "5/5 milestones (100%)" in captured.out
    assert live_forecast.RADAR_GAP_WARNING in captured.err
    assert "5/5 milestones (100%)" in (root / "reports/PROGRESS.md").read_text(encoding="utf-8")


def test_refresh_respects_cutoff_and_ignores_target_actual(stage2, monkeypatch):
    root, matrix = stage2
    completed = matrix[WEEK].iloc[-1] + pd.Timedelta(weeks=1)
    now = (completed + pd.Timedelta(days=1)).to_pydatetime().replace(tzinfo=timezone.utc)
    assert live_forecast.latest_completed_friday(now.replace(hour=0)) == completed
    assert live_forecast.latest_completed_friday(now - pd.Timedelta(seconds=1)) == matrix[WEEK].iloc[-1]

    refreshed = matrix[[WEEK, LEVEL]].copy()
    refreshed.loc[refreshed.index[-2], LEVEL] = 42.

    def refresh(args, *, root):
        assert args == ["--end-date", completed.date().isoformat()]
        refreshed.to_parquet(root / live_forecast.EIA, index=False)
        return 0

    monkeypatch.setattr(live_forecast.eia_client, "main", refresh)
    assert live_forecast.main(["--refresh-eia"], root=root, now=now) == 0
    path = root / live_forecast.FORECAST
    receipt = json.loads(path.read_text(encoding="utf-8"))
    assert receipt["refreshed_eia"] is True
    assert receipt["feature_staleness_weeks"] == 1
    assert receipt["models"][NOWCAST]["eia_lag_inventory_mmbbl"] == 42.
    refreshed.loc[refreshed.index[-1], LEVEL] = 93.
    assert live_forecast.main(["--refresh-eia"], root=root, now=now) == 0
    assert json.loads(path.read_text(encoding="utf-8"))["models"] == receipt["models"]
