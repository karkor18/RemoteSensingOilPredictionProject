"""Synthetic geometry, point-cloud, and runner checks for Milestone 4."""

import json
from math import pi

import geopandas as gpd
import numpy as np
import pdal
import pytest
from numpy.lib.recfunctions import append_fields
from shapely import affinity
from shapely.geometry import Point, Polygon

from cushing.stage1 import build_3d_tanks as runner
from cushing.stage1 import lidar_height
from cushing.stage1.circle_fit import METRIC_CRS, fit_circle
from cushing.stage1.lidar_height import CONSTRUCTION, EptSource, FLOATING, measure_shell, tank_bounds


X, Y, RADIUS = 705_000, 3_983_000, 20
OUTLINE = Point(X, Y).buffer(RADIUS, quad_segs=128)
POINT_DTYPE = [("X", "f8"), ("Y", "f8"), ("Z", "f8"), ("Classification", "u1"),
               ("ClassFlags", "u1"), ("GpsTime", "f8")]
GPS_TIME = 356_541_627.79  # 2022-12-31 in the verified M1 encoding


def sample(angle, radius, elevation, classification, flags=0):
    return (X + radius * np.cos(angle), Y + radius * np.sin(angle), elevation,
            classification, flags, GPS_TIME)


def cloud(roof_elev=114, rim_elev=116, *, berm=False):
    rows = []
    for sector in range(12):
        angle = (sector + 0.5) * (2 * pi / 12)
        pad = 100 + 0.02 * 25 * np.cos(angle) - 0.01 * 25 * np.sin(angle)
        elevation = pad + (4 if berm and sector in (8, 9) else 0)
        rows.extend(sample(angle, 25, elevation, 2) for _ in range(12))
        if berm:
            rows.extend(sample(angle, 25.5, pad + 5, 2) for _ in range(4))
        rows.extend(sample(angle, RADIUS - 0.25, min(roof_elev, rim_elev), 1) for _ in range(9))
        rows.extend(sample(angle, RADIUS, rim_elev, 1) for _ in range(3))
        rows.extend(sample(angle, RADIUS / 2, roof_elev, 1) for _ in range(7))
        rows.extend([sample(angle, RADIUS, 400, 7), sample(angle, RADIUS, 400, 1, flags=4)])
    return np.array(rows, dtype=POINT_DTYPE)


def test_circle_fit_accuracy_and_boundary_outlier():
    fit = fit_circle(OUTLINE)
    assert (fit.center_x, fit.center_y, fit.radius_m) == pytest.approx((X, Y, RADIUS), abs=0.002)
    assert (fit.center_lon, fit.center_lat) == pytest.approx((-96.73, 35.97), abs=0.05)
    assert fit.fit_rmse_m < 0.002
    assert fit.circularity > 0.999 and fit.fit_iou > 0.999
    assert fit.qa_flags == ()

    with_notch = OUTLINE.difference(Point(X + RADIUS, Y).buffer(5))
    robust = fit_circle(with_notch)
    assert (robust.center_x, robust.center_y, robust.radius_m) == pytest.approx((X, Y, RADIUS), abs=0.15)

    ellipse = fit_circle(affinity.scale(OUTLINE, xfact=1.8, yfact=0.65))
    assert {"low_circularity", "high_fit_rmse", "low_fit_iou"} <= set(ellipse.qa_flags)


@pytest.mark.parametrize("roof_elev,roof_type", [(109, FLOATING), (121, "fixed_or_domed_roof")])
def test_rim_separates_sunken_and_domed_roofs(roof_elev, roof_type):
    fit = fit_circle(OUTLINE)
    measurement = measure_shell(cloud(roof_elev), fit, roof_type=roof_type, naip_year=2023)
    assert measurement.ground_elev_m == pytest.approx(100)
    assert measurement.rim_elev_m == pytest.approx(116)
    assert measurement.interior_roof_elev_m == pytest.approx(roof_elev)
    assert measurement.rim_height_m == pytest.approx(16)
    assert measurement.shell_capacity_bbl == pytest.approx(pi * RADIUS**2 * 16 * 6.28981, rel=1e-4)
    assert (measurement.ground_pts, measurement.rim_pts, measurement.interior_pts) == (144, 144, 84)
    assert (measurement.ground_sectors, measurement.rim_sectors) == (12, 12)
    assert measurement.lidar_acquisition_start == measurement.lidar_acquisition_end == "2022-12-31"
    assert measurement.qa_flags == ("lidar_naip_year_mismatch",)


def test_robust_ground_plane_excludes_neighbor_and_berm_elevations():
    fit = fit_circle(OUTLINE)
    angle = pi / 12
    neighbor_pad = Point(*sample(angle, 25, 0, 0)[:2]).buffer(2)
    points = cloud(berm=True)
    # Dense, misclassified returns inside one neighboring footprint.
    neighbor = np.array([sample(angle, 25, 118, 2)] * 100, dtype=POINT_DTYPE)
    measurement = measure_shell(np.concatenate([points, neighbor]), fit, neighbors=neighbor_pad)
    assert measurement.ground_elev_m == pytest.approx(100, abs=0.05)
    assert measurement.ground_slope == pytest.approx(np.hypot(0.02, 0.01), abs=0.002)
    assert measurement.ground_sectors == 9
    assert measurement.ground_pts == 9 * 16
    assert "ground_sectors_rejected" in measurement.qa_flags


def test_sparse_implausible_and_construction_capacity():
    fit = fit_circle(OUTLINE)
    points = cloud(rim_elev=129)
    measurement = measure_shell(points, fit)
    assert measurement.rim_height_m == pytest.approx(29)
    assert "implausible_rim_height" in measurement.qa_flags
    construction = measure_shell(points, fit, roof_type=CONSTRUCTION)
    assert construction.shell_capacity_bbl is None
    assert "construction_or_empty_pad" in construction.qa_flags
    sparse = measure_shell(points[points["Classification"] == 2], fit)
    assert sparse.rim_height_m is sparse.shell_capacity_bbl is None
    assert "sparse_rim_support" in sparse.qa_flags


@pytest.mark.parametrize("high_sectors, recovered", [([2, 3, 4, 9, 10], True), ([2, 3, 9, 10], False)])
def test_mixed_ring_needs_coherent_high_sectors(high_sectors, recovered):
    points = cloud(roof_elev=105)
    x, y = points["X"] - X, points["Y"] - Y
    sectors = (np.arctan2(y, x) % (2 * pi) * 12 / (2 * pi)).astype(int)
    rim = np.isclose(np.hypot(x, y), RADIUS) & (points["Z"] == 116)
    points["Z"][rim & ~np.isin(sectors, high_sectors)] = 105
    points["Z"][rim & (sectors == 8)] = 121
    measurement = measure_shell(points, fit_circle(OUTLINE), roof_type=FLOATING)
    if recovered:
        assert measurement.rim_height_m == pytest.approx(16)
        assert measurement.rim_sector_iqr_m == pytest.approx(0)
        assert {"rim_sectors_rejected", "partial_rim_support"} <= set(measurement.qa_flags)
    else:
        assert measurement.rim_height_m is measurement.shell_capacity_bbl is None
        assert "inconsistent_rim_sectors" in measurement.qa_flags


def test_offset_wall_above_sunken_deck():
    points = cloud(roof_elev=102, rim_elev=102.4)
    # Opposite radial offsets simulate a ~2 m translation of the LiDAR wall.
    wall = []
    for sector in range(12):
        angle = (sector + 0.5) * pi / 6
        point = list(sample(angle, RADIUS, 116, 1))
        point[0] += 2
        wall.extend([tuple(point)] * 6)
    combined = np.concatenate([points, np.array(wall, dtype=POINT_DTYPE)])
    result = measure_shell(combined, fit_circle(OUTLINE), roof_type=FLOATING)
    assert result.rim_height_m == pytest.approx(16)
    assert "rim_search_widened" in result.qa_flags


@pytest.mark.parametrize("roof,height", [(FLOATING, 102.4), (FLOATING, 110),
                                        ("fixed_or_domed_roof", 102.4)])
def test_flat_pad_or_deck_without_distinct_wall(roof, height):
    result = measure_shell(cloud(roof_elev=height, rim_elev=height), fit_circle(OUTLINE), roof_type=roof)
    assert result.rim_height_m is result.shell_capacity_bbl is None
    assert any(flag.startswith("unresolved_") for flag in result.qa_flags)


def test_sparse_nominal_ring_recovers_domed_eave():
    base = cloud(roof_elev=123)
    base = base[np.abs(np.hypot(base["X"] - X, base["Y"] - Y) - RADIUS) > 1]
    roof = [sample((s + 0.5) * pi / 6, RADIUS + offset, z, 1)
            for s in range(12) for offset, z in [(-2, 119), (1.6, 115)] for _ in range(5)]
    result = measure_shell(np.concatenate([base, np.array(roof, dtype=POINT_DTYPE)]),
                           fit_circle(OUTLINE), roof_type="fixed_or_domed_roof")
    assert result.rim_height_m == pytest.approx(15)
    assert "rim_search_widened" in result.qa_flags


def test_cache_only_miss_never_executes_pdal(tmp_path, monkeypatch):
    monkeypatch.setattr(pdal, "Pipeline", lambda *_: pytest.fail("unexpected PDAL call"))
    with pytest.raises(lidar_height.EptReadError, match="cached EPT window"):
        EptSource(tmp_path, cache_only=True).read(tank_bounds(fit_circle(OUTLINE)))


def test_ept_verifies_z_and_reuses_cached_withheld_dimension(tmp_path, monkeypatch):
    points = cloud()
    points = append_fields(points, ["Withheld", "EptZ"],
                           [(points["ClassFlags"] & 4) != 0, points["Z"]], usemask=False)
    points = points[[name for name in points.dtype.names if name != "ClassFlags"]]
    requests = []

    class Pipeline:
        metadata = {"metadata": {
            "readers.ept": {"spatialreference": "EPSG:3857"},
            "filters.reprojection": {"spatialreference": "EPSG:32614"},
        }}
        arrays = [points]

        def __init__(self, spec):
            requests.append(json.loads(spec))

        def execute(self):
            return len(points)

    monkeypatch.setattr(pdal, "Pipeline", Pipeline)
    source = EptSource(tmp_path)
    bounds = tank_bounds(fit_circle(OUTLINE))
    extracted = source.read(bounds)
    assert np.array_equal(extracted["Z"], points["Z"])
    assert np.array_equal(source.read(bounds), extracted)
    assert len(requests) == 1
    assert requests[0][0]["filename"] == source.url
    assert "Withheld" in extracted.dtype.names and "EptZ" not in extracted.dtype.names
    points["Z"] += 10
    with pytest.raises(RuntimeError, match="changed the verified EPT elevations"):
        source.read(tuple(value + 160 for value in bounds))


def test_ept_retries_transient_errors_without_caching_failure(tmp_path, monkeypatch):
    attempts, delays = [], []

    def fail(spec):
        attempts.append(spec)
        raise RuntimeError("readers.ept: Could not read from 'example/ept.json'.")

    monkeypatch.setattr(pdal, "Pipeline", fail)
    monkeypatch.setattr(lidar_height, "sleep", delays.append)
    source = EptSource(tmp_path)
    bounds = tank_bounds(fit_circle(OUTLINE))
    with pytest.raises(lidar_height.EptReadError, match="Could not read"):
        source.read(bounds)
    assert len(attempts) == 4
    assert delays == [2, 4, 8]
    assert source.cached(bounds) is None
    assert list(tmp_path.iterdir()) == []


def test_runner_batches_nearby_tanks_and_keeps_failed_rows(tmp_path, monkeypatch):
    nearby = 70
    points = cloud()
    shifted = points.copy()
    shifted["X"] += nearby
    footprints = gpd.GeoDataFrame({"tank_id": ["a", "failed", "b"]}, geometry=[
        OUTLINE, affinity.translate(OUTLINE, xoff=500), affinity.translate(OUTLINE, xoff=nearby),
    ], crs=METRIC_CRS)
    requests = []

    def read(self, bounds):
        requests.append(bounds)
        if bounds[0] > X + nearby:
            raise lidar_height.EptReadError("transient HTTP failure")
        return np.concatenate([points, shifted])

    monkeypatch.setattr(EptSource, "read", read)
    output, flags = runner.build_tanks(footprints, "tanks", EptSource(tmp_path))
    assert len(requests) == 2
    assert requests[0][2] - requests[0][0] == pytest.approx(nearby + 2 * (RADIUS + 10), abs=0.01)
    assert output.tank_id.tolist() == ["a", "failed", "b"]
    assert output.rim_height_m.iloc[[0, 2]].tolist() == pytest.approx([16, 16])
    assert np.isnan(output.rim_height_m.iloc[1])
    assert json.loads(output.qa_flags.iloc[1]) == ["ept_read_failed"]
    assert flags["ept_read_failed"] == 1


@pytest.mark.parametrize("reviewed, extension", [(True, ".gpkg"), (False, ".parquet")])
def test_runner_schema_filter_and_id_mapping(tmp_path, monkeypatch, reviewed, extension):
    input_layer = "reviewed_tanks" if reviewed else "tank_detections"
    ids = ["tank-a", "tank-b"]
    attrs = {"roof_type": [FLOATING, FLOATING], "naip_year": [2023, 2023]}
    if reviewed:
        attrs.update(tank_id=ids, review_status=["accepted", "rejected"])
    else:
        attrs.update(detection_id=ids, confidence=[0.87, 0.9])
    frame = gpd.GeoDataFrame(attrs, geometry=[OUTLINE, Polygon()], crs=METRIC_CRS)
    source_file = tmp_path / "tanks.gpkg"
    frame.to_file(source_file, layer=input_layer)
    output_file = tmp_path / f"shells{extension}"

    def fake_read(self, bounds):
        assert bounds == pytest.approx(tank_bounds(fit_circle(OUTLINE)))
        return cloud(109)

    monkeypatch.setattr(EptSource, "read", fake_read)
    args = ["--input", str(source_file), "--output", str(output_file), "--layer", input_layer]
    if reviewed:
        args.append("--accepted-only")
    runner.main(args)
    output = (gpd.read_file(output_file, layer=runner.OUTPUT_LAYER) if reviewed
              else gpd.read_parquet(output_file))
    assert output.crs.to_epsg() == 32614
    assert output.tank_id.tolist() == (ids[:1] if reviewed else ids)
    assert output.iloc[0].rim_height_m == pytest.approx(16)
    assert output.iloc[0].lidar_z_unit == "metre"
    assert output.iloc[0].lidar_z_datum.startswith("NAVD88")
    assert output.iloc[0].geometry.geom_type == "Polygon"
    if reviewed:
        assert output.confidence.isna().all()
    else:
        assert output.confidence.tolist() == [0.87, 0.9]
        assert output.geometry.isna().tolist() == [False, True]
        assert json.loads(output.iloc[1].qa_flags) == ["invalid_footprint"]
