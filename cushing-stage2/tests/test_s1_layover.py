from math import hypot
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from cushing_stage2 import extract_s1, layover_ablation
from cushing_stage2.features import S1_SCENE_COUNT
from cushing_stage2.sentinel_grid import EPSG, build_grid, tank_zones
from cushing_stage2.sentinel_io import SceneDataError
from cushing_stage2.splits import WEEK
from cushing_stage2.train_models import FUSED, LEVEL, PRED_LEVEL, PRED_WOW, WOW


def test_layover_magnitude_and_direction():
    ascending = extract_s1.layover_shift(15, 37, "ASCENDING", convergence_deg=1.5)
    descending = extract_s1.layover_shift(15, 37, "DESCENDING", convergence_deg=1.5)
    assert hypot(*ascending) == pytest.approx(19.906, abs=0.005)
    assert hypot(*descending) == pytest.approx(hypot(*ascending))
    assert ascending[0] < -18 and descending[0] > 18
    assert ascending[1] < 0 and descending[1] < 0
    with pytest.raises(ValueError, match="orbit direction"):
        extract_s1.layover_shift(15, 37, "descending", look_azimuth_deg=77)
    with pytest.raises(ValueError, match="incidence"):
        extract_s1.layover_shift(15, 0, "ascending")


@pytest.mark.parametrize("orbit", ["ascending", "descending"])
def test_layover_resamples_same_scene(monkeypatch, orbit):
    centers = [Point(705000, 3983000), Point(705100, 3983000)]
    tanks = gpd.GeoDataFrame({"tank_id": ["measured", "unresolved"], "rim_height_m": [15., np.nan],
                              "radius_m": [20., 20.]}, geometry=[p.buffer(20) for p in centers], crs=EPSG)
    grid = build_grid(tanks)
    zones = tank_zones(tanks, tanks, grid)
    item = SimpleNamespace(assets={"vv": "vv", "vh": "vh"}, properties={
        "view:incidence_angle": 37., "view:azimuth": extract_s1.NOMINAL_LOOK[orbit],
    })
    monkeypatch.setattr(extract_s1, "signed_scene", lambda *_: item)
    scene = {"item_id": "test", "orbit_state": orbit, "relative_orbit": 1, "epsg": EPSG}
    shifted, _ = extract_s1._shifted_zones(tanks, zones, grid, scene, item.properties, None)
    power = np.ones(grid.shape, dtype=np.float32)
    shifted_only = np.setdiff1d(shifted[0].rim, zones[0].rim)
    assert len(shifted_only) > 0
    power.ravel()[shifted_only] = 10
    monkeypatch.setattr(extract_s1, "read_aoi_band", lambda *_, **__: power)
    before = extract_s1.extract_scene(None, scene, grid, zones)
    after = extract_s1.extract_scene(None, scene, grid, zones, tanks=tanks)
    assert before[0]["rim_vv_db_mean"] == 0
    assert after[0]["rim_vv_db_mean"] > 0
    assert (after[0]["layover_east_m"] < 0) == (orbit == "ascending")
    assert after[0]["layover_incidence_source"] == "view:incidence_angle"
    assert after[1]["layover_east_m"] is None
    assert after[1]["rim_vv_db_mean"] == before[1]["rim_vv_db_mean"]
    item.properties.clear()
    with pytest.raises(SceneDataError, match="incidence"):
        extract_s1.extract_scene(None, scene, grid, zones, tanks=tanks)
    fallback = extract_s1.extract_scene(None, scene, grid, zones, tanks=tanks, nominal_incidence=37)
    assert fallback[0]["layover_incidence_source"] == "nominal"
    assert fallback[0]["layover_azimuth_source"] == "nominal orbit"


def test_paired_layover_scores_use_common_active_weeks():
    before = pd.DataFrame({
        WEEK: pd.date_range("2022-01-07", periods=4, freq="W-FRI"), "fold": [1, 1, 2, 2], "model": FUSED,
        LEVEL: [20, 25, 30, 35], PRED_LEVEL: [21, 25, 28, 31], WOW: [2, 5, 5, 5],
        PRED_WOW: [3, 5, 3, 1], S1_SCENE_COUNT: [1, 1, 0, 1],
    })
    after = before.assign(**{PRED_LEVEL: [22, 24, 30, 32], S1_SCENE_COUNT: [1, 0, 1, 1]})
    result = layover_ablation._paired_scores(before, after)
    assert result["original"]["mae_mmbbl"] == 1.75
    assert result["layover_adjusted"]["mae_mmbbl"] == 1.5
    assert all(row["radar_active_oof_weeks"] == 2 for row in result.values())
    with pytest.raises(ValueError, match="different held-out Fridays"):
        layover_ablation._paired_scores(before, after.iloc[1:])
