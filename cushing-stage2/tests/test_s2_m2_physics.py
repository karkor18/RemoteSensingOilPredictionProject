import hashlib
import json
from dataclasses import replace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from cushing_stage2 import features as m2
from cushing_stage2.registry import FLOATING_ROOF
from cushing_stage2.shadow_sim import Cylinder, PixelGrid, match_shadow, simulate_shadow


def registry():
    return pd.DataFrame({
        "tank_id": ["a", "b", "c"], "roof_type": FLOATING_ROOF,
        "center_x": [500000, 500100, 500200], "center_y": 4000000,
        "radius_m": [40, 30, 40], "rim_height_m": [16, 20, np.nan],
        "shell_capacity_bbl": [100000, 300000, np.nan],
    })


def optical(tank, item, time, ratio, **kwargs):
    return dict({"tank_id": tank, "item_id": item, "datetime_utc": pd.Timestamp(time, tz="UTC"),
                 "valid_pixel_count": 8, "valid_pixel_frac": 1., "brightness_mean": ratio * 0.2,
                 "exterior_brightness_median": 0.2, "exterior_valid_pixel_count": 20,
                 "solar_elevation_deg": 30., "solar_azimuth_deg": 90.}, **kwargs)


def radar(tank, item, time, orbit, track, vv, **kwargs):
    return dict({"tank_id": tank, "item_id": item, "datetime_utc": pd.Timestamp(time, tz="UTC"),
                 "valid_pixel_count": 8, "rim_valid_pixel_count": 4, "orbit_state": orbit,
                 "relative_orbit": track, "vv_db_mean": vv, "vh_db_mean": vv - 6.,
                 "vh_vv_ratio_db": -6., "rim_vv_db_mean": vv + 2., "rim_vh_db_mean": vv - 3.}, **kwargs)


def fridays(*dates):
    return pd.DataFrame({m2.WEEK: pd.to_datetime(list(dates)), "inventory_mmbbl": np.arange(len(dates)) + 30.})


def test_shadow_rotation_nested_crescents_and_exact_grid():
    tank = Cylinder(0., 0., 40., 18.)
    grid = PixelGrid(-50, 50, (10, 10))
    fills = [0., 0.25, 0.5, 0.75, 1.]
    north = simulate_shadow(tank, grid, 0., 45., fills)
    for azimuth, turns in [(90, 1), (180, 2), (270, 3)]:
        shade = simulate_shadow(tank, grid, azimuth, 45., fills)
        np.testing.assert_array_equal(shade, np.rot90(north, -turns, axes=(1, 2)))
    assert np.all(np.diff(north, axis=0) <= 0)
    assert np.all(np.diff(north.sum(axis=(1, 2))) < 0)
    assert np.max(north[-1]) == 0 and north[0, :5].sum() > north[0, 5:].sum()
    assert np.all((north >= 0) & (north <= 1)) and np.any((north > 0) & (north < 1))
    # Independent ray test on a cropped, off-center grid at a non-cardinal azimuth.
    crop = PixelGrid(-27, 43, (3, 5))
    x = crop.x0 + (np.arange(100) + 0.5) * 0.5
    y = crop.y0 - (np.arange(60)[:, None] + 0.5) * 0.5
    az = np.deg2rad(37)
    reach = 0.6 * tank.rim_height_m / np.tan(np.deg2rad(31))
    shadow = (np.hypot(x, y) <= 40) & (np.hypot(x + reach*np.sin(az), y + reach*np.cos(az)) > 40)
    np.testing.assert_array_equal(simulate_shadow(tank, crop, 37, 31, [0.4])[0],
                                  shadow.reshape(3, 20, 5, 20).mean(axis=(1, 3)))


def test_match_recovers_emptiness_under_albedo_haze_jitter_and_missing_pixels():
    tank = Cylinder(0., 0., 40., 18.)
    grid = PixelGrid(-50., 50., (10, 10))
    shifted = replace(tank, center_x=2.5, center_y=-2.5)
    fills = [0.15, 0.45, 0.7]
    masks = simulate_shadow(shifted, grid, 123., 27., fills)
    estimates = []
    for mask, fill, sun, contrast in zip(masks, fills, [0.4, 0.27, 0.6], [0.16, 0.08, 0.3], strict=True):
        pixels = sun - contrast * mask
        pixels[4, 5] = np.nan
        fit = match_shadow(pixels, tank, grid, 123., 27.)
        assert fit.sim_fill_frac == pytest.approx(fill)
        assert fit.sim_r2 == pytest.approx(1) and fit.sim_rmse < 1e-12
        estimates.append(1 - fit.sim_fill_frac)
    assert np.all(np.diff(estimates) < 0)
    # An unsearched registration with independent sample noise is a less
    # favorable case than exact recovery on the registration search grid.
    shifted = replace(tank, center_x=2.9, center_y=-2.1)
    shade = simulate_shadow(shifted, grid, 123., 27., [0.45])[0]
    x = grid.x0 + (np.arange(200) + 0.5) * 0.5 - shifted.center_x
    y = grid.y0 - (np.arange(200)[:, None] + 0.5) * 0.5 - shifted.center_y
    outside = (np.hypot(x, y) > tank.radius_m).reshape(10, 20, 10, 20).mean(axis=(1, 3))
    noise = np.random.default_rng(8).normal(0, 0.001, grid.shape)
    fit = match_shadow(0.3 - 0.15 * shade + 0.06 * outside + noise, tank, grid, 123., 27.)
    assert fit.sim_fill_frac == pytest.approx(0.45, abs=0.05)
    assert fit.sim_r2 > 0.98 and fit.sim_rmse < 0.005
    for pixels in (np.ones(grid.shape), np.full(grid.shape, np.nan)):
        assert np.isnan(match_shadow(pixels, tank, grid, 123., 27.).sim_fill_frac)


def test_friday_cutoff_windows_age_and_weighted_clear_coverage():
    source = registry()
    tanks = m2.prepare_tanks(source)
    imp = np.pi * 40**2 * 18 * 6.28981
    assert pd.isna(source.loc[2, "rim_height_m"]) and pd.isna(tanks.loc["c", "shell_capacity_bbl"])
    assert tanks.loc["c", "height_imputed"] and tanks.loc["c", "sim_height_m"] == 18
    assert tanks.loc["c", "weight_bbl"] == pytest.approx(imp)
    total = 400000 + imp
    records = [
        optical("a", "fri", "2024-01-05 23:59:59.999999", 1.),
        optical("a", "thu", "2024-01-04", 0.5),
        optical("a", "fri-overlap", "2024-01-05 23:59:59.999999", 8., valid_pixel_count=7),
        optical("b", "fri", "2024-01-05 23:59:59.999999", 0.25),
        optical("c", "sat", "2024-01-06 00:00:00", 2.),
        optical("b", "cloudy", "2024-01-11", 100., valid_pixel_frac=0.25),
    ]
    sar = [radar("a", "sat-s1", "2024-01-06", "descending", 2, -18.)]
    days = fridays("2023-12-29", "2024-01-05", "2024-01-12", "2024-01-19")
    def matrix(s2, s1):
        return m2.weekly_features(days, tanks, m2.optical_features(s2, tanks), m2.sar_features(s1, tanks))
    raw, raw_sar = pd.DataFrame(records), pd.DataFrame(sar)
    result = matrix(raw, raw_sar)
    # Prefix invariance covers *all* features including baselines and age.
    prefix = matrix(raw[raw.datetime_utc < pd.Timestamp("2024-01-06", tz="UTC")], raw_sar.iloc[:0])
    pd.testing.assert_frame_equal(result.iloc[:2], prefix.iloc[:2])
    assert len(result) == 4 and result.inventory_mmbbl.tolist() == days.inventory_mmbbl.tolist()
    assert result.loc[0, "s2_clear_capacity_frac_7d"] == 0 and np.isnan(result.loc[0, "s2_days_since_clear_pass"])
    assert result.loc[1, "s2_clear_capacity_frac_7d"] == pytest.approx(400000/total)
    assert result.loc[1, "s2_pad_brightness_ratio_7d"] == pytest.approx(0.375)
    assert result.loc[1, "s2_solar_elevation_deg_7d"] == 30
    assert np.isnan(result.loc[1, "s2_sim_fill_frac_7d"])
    assert result.loc[1, "s1_descending_pass_count_14d"] == 0
    assert result.loc[2, "s1_descending_pass_count_7d"] == 1
    assert result.loc[2, "s2_clear_capacity_frac_7d"] == pytest.approx(imp/total)
    assert result.loc[2, "s2_pad_brightness_ratio_7d"] == 2
    assert result.loc[2, "s2_pad_brightness_ratio_14d"] == pytest.approx((150000 + 2*imp)/total)
    assert result.loc[2, "s2_days_since_clear_pass"] == pytest.approx((7*400000 + 6*imp)/total)
    assert result.loc[3, "s2_clear_capacity_frac_7d"] == 0
    assert result.loc[3, "s2_clear_capacity_frac_14d"] == pytest.approx(imp/total)


def test_scalar_darkening_solar_geometry_and_pad_qa():
    tanks = m2.prepare_tanks(registry())
    azimuth = 90 + tanks.loc["c", "convergence_deg"]
    rows = [
        optical("c", "east", "2024-01-04", 0.6, valid_pixel_frac=0.5, solar_azimuth_deg=azimuth),
        optical("c", "missing-pad", "2024-01-05", 0.6, exterior_valid_pixel_count=0),
        optical("a", "unusable", "2024-01-04", 1., valid_pixel_count=0),
    ]
    result = m2.optical_features(pd.DataFrame(rows), tanks).set_index("item_id")
    assert set(result.index) == {"east", "missing-pad"} and result.height_imputed.all()
    expected = 0.4 * np.tan(np.deg2rad(30)) * 40/18
    assert result.loc["east", "darkening_index"] == pytest.approx(expected)
    assert result.loc["east", "darkening_east"] == pytest.approx(expected)
    assert result.loc["east", "darkening_north"] == pytest.approx(0, abs=1e-12)
    assert np.isnan(result.loc["missing-pad", "pad_brightness_ratio"])
    assert result[m2.SIM].isna().all().all()


def test_sar_baselines_orbits_tracks_and_delayed_availability():
    tanks = m2.prepare_tanks(registry())
    raw = [
        radar("a", "up-1", "2024-01-01", "ascending", 1, -10.),
        radar("a", "up-2", "2024-01-03", "ascending", 1, -14.),
        radar("a", "up-3", "2024-01-05", "ascending", 1, -16.),
        radar("b", "up-3", "2024-01-05", "ascending", 1, -6.),
        radar("a", "down", "2024-01-05", "descending", 10, -29.),
        radar("a", "other-track", "2024-01-05", "ascending", 2, -25.),
        radar("a", "late", "2024-01-02", "ascending", 1, 11., first_available_utc="2024-01-06"),
    ]
    for row in raw:
        row.setdefault("first_available_utc", row["datetime_utc"])
    sar = m2.sar_features(pd.DataFrame(raw[::-1]), tanks)
    indexed = sar.loc[sar.tank_id == "a"].set_index("item_id")
    assert indexed.loc["up-3", "vv_db_anomaly"] == -4
    assert indexed.loc["up-3", "vv_db_z"] == pytest.approx(-4 / np.sqrt(8))
    assert indexed.loc["up-3", "rim_minus_interior_vv_db"] == 2
    assert indexed.loc["up-3", "rim_minus_interior_vh_db"] == 3
    assert np.isnan(indexed.loc["up-3", "vh_vv_ratio_db_z"])
    assert indexed.loc[["down", "other-track"], "vv_db_anomaly"].isna().all()
    assert sar.loc[sar.tank_id.eq("b"), "vv_db_anomaly"].isna().all()
    scalar = optical("a", "later", "2024-01-05", 0.5, first_available_utc="2024-01-06")
    s2 = m2.optical_features(pd.DataFrame([scalar]), tanks)
    matrix = m2.weekly_features(fridays("2024-01-05", "2024-01-12"), tanks, s2, sar)
    first = matrix.iloc[0]
    assert first.s1_ascending_pass_count_7d == 4 and first.s1_descending_pass_count_7d == 1
    assert first.s1_descending_vv_db_7d == -29
    assert first.s1_ascending_vv_db_7d == pytest.approx(((-10-14-16-25)/4 - 6*3)/4)
    assert first.s2_clear_capacity_frac_7d == 0 and np.isnan(first.s2_days_since_clear_pass)
    assert matrix.iloc[1].s2_days_since_clear_pass == 7


def test_cli_publishes_mixed_patch_and_scalar_matrix_receipt_and_progress(tmp_path):
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest = {"milestones": {"S2-M2": {"title": "Physics Features", "tasks": {
        name: {"label": name, "complete": False} for name in ("tank_features", "weekly_features")}}}}
    (reports / "stage2_progress.json").write_text(json.dumps(manifest))
    source = registry()
    geometry = [Point(x, y).buffer(r) for x, y, r in zip(source.center_x, source.center_y, source.radius_m)]
    path = tmp_path / "registry.parquet"
    gpd.GeoDataFrame(source.assign(lidar_qa_status=["measured", "measured", "unresolved"]),
                     geometry=geometry, crs=32614).to_parquet(path)
    fridays("2024-01-05").to_parquet(processed / "eia_cushing_weekly.parquet")
    s2 = pd.DataFrame([optical("a", "no-patch", "2024-01-01", 0.5), optical("c", "patch", "2024-01-04", 0.5)])
    s2.to_parquet(processed / "s2_tank_observations.parquet")
    pd.DataFrame([radar("c", "sar", "2024-01-05", "ascending", 9, -10.)]).to_parquet(
        processed / "s1_tank_observations.parquet")
    tank = Cylinder(500200, 4000000, 40, 18)
    grid = PixelGrid(500150, 4000050, (10, 10))
    az = 90 - m2.prepare_tanks(source).loc["c", "convergence_deg"]
    patch = 0.3 - 0.1 * simulate_shadow(tank, grid, az, 30, [0.4])[0]
    patches = tmp_path / "patches.parquet"
    pd.DataFrame([dict(item_id="patch", tank_id="c", x0=grid.x0, y0=grid.y0,
                       brightness=patch.tolist())]).to_parquet(patches)
    assert m2.main(["--registry-path", str(path), "--patches", str(patches)], root=tmp_path) == 0
    receipt = json.loads((reports / "s2_m2_feature_receipt.json").read_text())
    assert receipt["s2_clear_scalar_only"] == receipt["s2_successful_fits"] == 1
    assert receipt["height_imputed_tank_ids"] == receipt["capacity_imputed_tank_ids"] == ["c"]
    destination = tmp_path / receipt["parquet"]
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == receipt["parquet_sha256"]
    row = pd.read_parquet(destination).iloc[0]
    assert row.s2_sim_fill_frac_7d == pytest.approx(0.4)
    assert row.s2_sim_r2_7d == pytest.approx(1)
    assert 0 < row.s2_sim_capacity_frac_7d < row.s2_clear_capacity_frac_7d < 1
    assert np.isnan(row.s1_descending_vv_db_7d) and row.s1_descending_pass_count_7d == 0
    assert "2/2 tasks" in (reports / "PROGRESS.md").read_text()
    # Rerunning the normal M1 scalar-only entry point replaces both outputs.
    assert m2.main(["--registry-path", str(path)], root=tmp_path) == 0
    receipt = json.loads((reports / "s2_m2_feature_receipt.json").read_text())
    assert receipt["s2_clear_scalar_only"] == 2 and receipt["s2_successful_fits"] == 0
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == receipt["parquet_sha256"]
    assert pd.isna(pd.read_parquet(destination).iloc[0].s2_sim_fill_frac_7d)
    # The live calendar can include a Friday with satellite inputs but no EIA target.
    snapshot = destination.read_bytes()
    assert m2.main(["--registry-path", str(path), "--through-friday", "2024-01-12"], root=tmp_path) == 0
    live = pd.read_parquet(tmp_path / m2.LIVE_MATRIX)
    assert live[m2.WEEK].iloc[-1] == pd.Timestamp("2024-01-12")
    assert pd.isna(live.iloc[-1]["inventory_mmbbl"])
    assert live.iloc[-1]["s1_ascending_pass_count_14d"] == 1
    assert destination.read_bytes() == snapshot
