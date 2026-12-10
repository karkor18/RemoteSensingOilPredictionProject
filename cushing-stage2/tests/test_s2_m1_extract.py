import json
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
import requests
from pvlib.solarposition import get_solarposition
from rasterio.transform import from_origin
from shapely.geometry import Point

from cushing_stage2 import extract_s1, extract_s2, sentinel_checkpoints, sentinel_grid, sentinel_io, stac_discovery
from cushing_stage2.progress import load_progress
from cushing_stage2.registry import FLOATING_ROOF
from cushing_stage2.sentinel_checkpoints import _merge_years, checkpoint_signature, process_year
from cushing_stage2.sentinel_grid import EPSG, Grid, build_grid, tank_zones
from cushing_stage2.sentinel_io import SceneDataError, read_aoi_band, read_with_retry


@pytest.fixture(autouse=True)
def disable_http(monkeypatch):
    def no_http(*args, **kwargs):
        pytest.fail("S2-M1 tests must stay offline.")

    monkeypatch.setattr(requests.Session, "request", no_http)


@pytest.fixture
def tank_grid():
    tank = Point(500055, 3999945).buffer(19)
    neighbor = Point(500085, 3999945).buffer(10.5)
    footprints = gpd.GeoDataFrame(
        {"tank_id": ["floating-1", "fixed-1"], "radius_m": [19, 10.5]},
        geometry=[tank, neighbor], crs=f"EPSG:{EPSG}",
    )
    tanks = footprints.iloc[:1]
    grid = Grid((500000, 3999880, 500120, 4000000), (12, 12),
                from_origin(500000, 4000000, 10, 10), (-96.77, 35.99))
    return tanks, footprints, grid


def test_s2_clear_interior_and_exterior_ring_excluding_neighbor(tank_grid):
    tanks, footprints, grid = tank_grid
    [zone] = tank_zones(tanks, footprints, grid)
    [without_neighbor] = tank_zones(tanks, tanks, grid)
    neighbor_pixel = 5 * grid.shape[1] + 8
    assert neighbor_pixel in without_neighbor.exterior
    assert neighbor_pixel not in zone.exterior
    assert not np.intersect1d(zone.interior, zone.exterior).size
    assert len(zone.interior) == 9
    assert build_grid(tanks).bounds == (499830, 3999720, 500280, 4000170)

    scl = np.full(grid.shape, 5, dtype=np.uint8)
    scl.ravel()[zone.interior] = [2, 4, 5, 6, 3, 8, 9, 10, 11]
    radiometry = {}
    for i, band in enumerate(extract_s2.BANDS):
        data = np.full(grid.shape, 0.9, dtype=np.float32)
        data.ravel()[zone.interior] = (i + 1) / 10
        data.ravel()[zone.exterior] = (i + 5) / 10
        radiometry[band] = data
    [row] = extract_s2.optical_observations([zone], radiometry, scl)
    assert row["valid_pixel_frac"] == pytest.approx(4 / 9)
    assert row["b02_mean"] == pytest.approx(0.1)
    assert row["b08_p90"] == pytest.approx(0.4)
    assert row["brightness_p10"] == pytest.approx(0.2)
    assert row["exterior_brightness_median"] == pytest.approx(0.6)

    scl.ravel()[zone.interior[0]] = 0
    radiometry["B08"].ravel()[zone.interior[1]] = np.nan
    [masked] = extract_s2.optical_observations([zone], radiometry, scl)
    assert masked["valid_pixel_count"] == 2


def test_aoi_window_resamples_scl_to_10m_with_nearest(tmp_path):
    path = tmp_path / "synthetic_scl.tif"
    data = np.array([[5, 8], [3, 11]], dtype=np.uint8)
    with rasterio.open(path, "w", driver="GTiff", height=2, width=2, count=1,
                       dtype="uint8", crs=f"EPSG:{EPSG}", transform=from_origin(500000, 4000000, 20, 20)) as dst:
        dst.write(data, 1)
    grid = Grid((500010, 3999960, 500050, 4000000), (4, 4),
                from_origin(500010, 4000000, 10, 10), (-96.77, 35.99))
    sampled = read_aoi_band(SimpleNamespace(href=str(path), extra_fields={}), grid)
    expected = np.array([[5, 8, 8, np.nan], [5, 8, 8, np.nan], [3, 11, 11, np.nan], [3, 11, 11, np.nan]])
    np.testing.assert_array_equal(sampled, expected)


def test_boa_metadata_keeps_negative_reflectance_and_masks_zero_dn():
    xml = b"""<p:Meta xmlns:p="urn:test"><PROCESSING_BASELINE>05.11</PROCESSING_BASELINE>
      <BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE>
      <BOA_ADD_OFFSET band_id="1">-1000</BOA_ADD_OFFSET>
      <BOA_ADD_OFFSET band_id="2">-1000</BOA_ADD_OFFSET>
      <BOA_ADD_OFFSET band_id="3">-1000</BOA_ADD_OFFSET>
      <BOA_ADD_OFFSET band_id="7">-1000</BOA_ADD_OFFSET></p:Meta>"""
    quantification, offsets = extract_s2.boa_calibration(xml)
    assert offsets == (-1000, -1000, -1000, -1000)
    observed = extract_s2.surface_reflectance(np.array([0, 800, 1000, 3000]), quantification, offsets[0])
    np.testing.assert_allclose(observed, [np.nan, -0.02, 0, 0.2], equal_nan=True)


def test_s1_linear_backscatter_and_paired_interior_and_rim(tank_grid):
    tanks, footprints, grid = tank_grid
    [zone] = tank_zones(tanks, footprints, grid)
    v = extract_s1.linear_to_db(np.array([1, 0.1, 0.01, 0, -1, np.nan, np.inf]))
    np.testing.assert_allclose(v[:3], [0, -10, -20], atol=1e-6)
    assert np.isnan(v[3:]).all()
    vv, vh = np.full(grid.shape, 0.1), np.full(grid.shape, 0.01)
    vv.ravel()[zone.interior[0]] = 0
    vv.ravel()[zone.rim] = 0.01
    vh.ravel()[zone.rim] = 0.001
    [row] = extract_s1.sar_observations([zone], vv, vh)
    assert row["valid_pixel_frac"] == pytest.approx(8 / 9)
    assert row["rim_valid_pixel_frac"] == 1
    assert row["vv_db_mean"] == pytest.approx(-10, abs=1e-5)
    assert row["vh_vv_ratio_db"] == pytest.approx(-10, abs=1e-5)
    assert row["rim_vh_db_median"] == pytest.approx(-30, abs=1e-5)


def test_pvlib_solar_angles_use_scene_utc_at_centroid():
    timestamp = datetime(2023, 6, 21, 17, 43, 12, tzinfo=timezone.utc)
    lonlat = (-96.77, 35.99)
    angles = extract_s2.solar_angles(timestamp, lonlat)
    expected = get_solarposition(pd.DatetimeIndex([timestamp]), latitude=lonlat[1], longitude=lonlat[0]).iloc[0]
    assert angles["solar_zenith_deg"] == pytest.approx(expected.zenith)
    assert angles["solar_azimuth_deg"] == pytest.approx(expected.azimuth)
    assert angles["solar_elevation_deg"] == pytest.approx(expected.elevation)
    assert 60 < angles["solar_elevation_deg"] < 90


def test_discovery_paginates_deduplicates_and_preserves_orbit():
    timestamp = datetime(2024, 11, 13, 15, tzinfo=timezone.utc)
    item = SimpleNamespace(id="s1-item", datetime=timestamp, assets={}, properties={
        "sat:orbit_state": "ascending", "sat:relative_orbit": 33, "proj:code": "EPSG:32614",
    })
    optical = SimpleNamespace(id="S2A_MSIL2A_TEST_T14SPF_TAG", datetime=timestamp, assets={}, properties={
        "eo:cloud_cover": 12.5,
    })
    client = Mock()
    client.search.return_value.pages.side_effect = [iter([[item], [item]]), iter([[optical]])]
    start, end = date(2024, 11, 1), date(2024, 11, 13)
    bbox = (-97, 35, -96, 36)
    sar = stac_discovery.discover(client, "s1", bbox, start, end, 60)
    opt = stac_discovery.discover(client, "s2", bbox, start, end, 60)
    assert len(sar) == 1 and sar[0]["relative_orbit"] == 33
    assert sar[0]["epsg"] == 32614
    assert opt[0]["mgrs_tile"] == "14SPF" and opt[0]["epsg"] == 32614
    assert client.search.call_args_list[0].kwargs["query"] is None
    assert client.search.call_args.kwargs["query"] == {"eo:cloud_cover": {"lte": 60}}
    assert client.search.call_args.kwargs["datetime"].endswith("2024-11-13T23:59:59.999999Z")
    assert stac_discovery.summarize_catalog(sar, "s1", range(2024, 2025))["by_orbit_state"] == {
        "ascending": 1, "descending": 0, "unknown": 0,
    }


def test_checkpoint_resume_failed_scenes_and_merge(tmp_path):
    timestamp = datetime(2026, 11, 14, 5, tzinfo=timezone.utc)  # Friday 23:00 in Cushing.
    scenes = [
        {"item_id": item, "date_utc": timestamp.date(), "datetime_utc": timestamp,
         "orbit_state": orbit, "relative_orbit": track}
        for item, orbit, track in [("item-a", "ascending", 33), ("item-b", "descending", 41)]
    ]
    path = tmp_path / "s1_obs_2026.parquet"
    schema = pa.schema([*stac_discovery.CATALOG_SCHEMAS["s1"], ("tank_id", pa.string()), *extract_s1.METRIC_FIELDS])
    signature = checkpoint_signature(scenes, "registry-a", "s1")
    result = [{"tank_id": "floating-1", "valid_pixel_count": 8}]
    first_run = Mock(side_effect=[result, SceneDataError("HTTP timeout")])
    first = process_year(path, scenes, schema, signature, first_run)
    assert first["succeeded"] == 1 and "item-b" in first["failed_items"]
    retry = Mock(return_value=result)
    second = process_year(path, scenes, schema, signature, retry)
    retry.assert_called_once_with(scenes[1])
    assert second["succeeded"] == 2 and not second["failed_items"]
    cached = Mock(side_effect=AssertionError("Already processed"))
    assert process_year(path, scenes, schema, signature, cached)["rows"] == 2
    assert cached.call_count == 0

    merged = tmp_path / "s1_tank_observations.parquet"
    assert _merge_years([path], merged, schema) == {
        "tanks_with_valid_pixels": 1, "weekly_valid_tank_counts": {"2026-11-13": 1},
    }
    table = pq.read_table(merged)
    assert table["orbit_state"].to_pylist() == ["ascending", "descending"]
    assert table["relative_orbit"].to_pylist() == [33, 41]

    updated = checkpoint_signature(scenes, "registry-b", "s1")
    assert updated != signature
    reprocess = Mock(return_value=result)
    assert process_year(path, scenes, schema, updated, reprocess)["rows"] == 2
    assert reprocess.call_count == 2


def test_retry_and_redact_signed_url(monkeypatch, capsys):
    wait = Mock()
    monkeypatch.setattr(sentinel_io.time, "sleep", wait)
    load = Mock(side_effect=[requests.Timeout("https://blob.test/a.tif?sig=secret"), "result"])
    assert read_with_retry(load, "item-a") == "result"
    wait.assert_called_once_with(1)
    assert "sig=secret" not in capsys.readouterr().out


def test_cli_catalog_extract_merge_and_resume_offline(monkeypatch, tmp_path, tank_grid, capsys):
    _, footprints, _ = tank_grid
    registry = tmp_path / "registry.parquet"
    footprints.assign(
        roof_type=[FLOATING_ROOF, "fixed_or_domed_roof"], rim_height_m=12.0, lidar_qa_status="measured",
    ).to_parquet(registry)
    monkeypatch.setattr(sentinel_grid, "EXPECTED_TANKS", 1)
    reports = tmp_path / "reports"
    reports.mkdir()
    manifest = load_progress(tmp_path)
    for task in manifest["milestones"]["S2-M1"]["tasks"].values():
        task["complete"] = False
    manifest_path = reports / "stage2_progress.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    timestamp = datetime(2026, 11, 13, 16, tzinfo=timezone.utc)
    optical = SimpleNamespace(id="s2-item", datetime=timestamp, assets={}, properties={"proj:epsg": EPSG})
    radar = SimpleNamespace(id="s1-item", datetime=timestamp, assets={}, properties={
        "proj:epsg": EPSG, "sat:orbit_state": "descending", "sat:relative_orbit": 41,
        "view:incidence_angle": 37., "view:azimuth": 283.,
    })
    client = Mock()
    client.search.return_value.pages.side_effect = [iter([[optical]]), iter([[radar]])]
    open_catalog = Mock(return_value=client)
    monkeypatch.setattr(stac_discovery, "open_stac", open_catalog)
    monkeypatch.setattr(sentinel_checkpoints, "open_stac", open_catalog)

    cli_args = ["--registry-path", str(registry)]
    assert stac_discovery.main([*cli_args, "--start-date", "2026-11-13", "--end-date", "2026-11-13"], root=tmp_path) == 0
    assert "2/5 tasks" in capsys.readouterr().out

    def s2_scene(collection, scene, grid, zones, session):
        bands = {key: np.full(grid.shape, 0.2, dtype=np.float32) for key in extract_s2.BANDS}
        angles = extract_s2.solar_angles(scene["datetime_utc"], grid.centroid_lonlat)
        return [{**row, **angles} for row in extract_s2.optical_observations(zones, bands, np.full(grid.shape, 5))]

    monkeypatch.setattr(extract_s2, "extract_scene", s2_scene)
    sar_item = SimpleNamespace(assets={"vv": "vv", "vh": "vh"}, properties=radar.properties)
    monkeypatch.setattr(extract_s1, "signed_scene", lambda *_: sar_item)
    monkeypatch.setattr(extract_s1, "read_aoi_band",
                        lambda asset, grid, **_: np.full(grid.shape, 0.1 if asset == "vv" else 0.01))
    assert extract_s2.main(cli_args, root=tmp_path) == 0
    assert extract_s1.main(cli_args, root=tmp_path) == 0
    assert "5/5 tasks" in capsys.readouterr().out

    processed = tmp_path / "data/processed"
    radar_rows = pq.read_table(processed / "s1_tank_observations.parquet").to_pylist()
    optical_rows = pq.read_table(processed / "s2_tank_observations.parquet").to_pylist()
    assert len(radar_rows) == len(optical_rows) == 1
    assert radar_rows[0]["relative_orbit"] == 41
    assert optical_rows[0]["exterior_brightness_median"] == pytest.approx(0.2)
    for sensor in ("s1", "s2"):
        receipt = json.loads((reports / f"s2_m1_{sensor}_extraction_receipt.json").read_text(encoding="utf-8"))
        assert receipt["weekly_valid_tank_counts"] == {"2026-11-13": 1}

    original = (processed / "s1_tank_observations.parquet").read_bytes()
    assert extract_s1.main([*cli_args, "--layover"], root=tmp_path) == 0
    shifted = pq.read_table(processed / "s1_layover_tank_observations.parquet").to_pylist()
    assert shifted[0]["layover_east_m"] > 0
    assert shifted[0]["layover_incidence_deg"] == 37
    assert (processed / "s1_tank_observations.parquet").read_bytes() == original

    open_catalog.reset_mock()
    assert extract_s2.main(cli_args, root=tmp_path) == 0
    open_catalog.assert_not_called()
