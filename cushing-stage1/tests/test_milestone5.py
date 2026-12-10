"""Synthetic checks for the Milestone 5 export, benchmark and publication."""

import json
import struct

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import MultiPolygon, Point, box

from cushing.stage1 import export_registry as registry
from cushing.stage1 import publish_stage1 as publication
from cushing.stage1.benchmark_registry import compare_capacity
from cushing.stage1.circle_fit import METRIC_CRS, TO_LON_LAT
from cushing.stage1.lidar_height import BARRELS_PER_M3


@pytest.fixture
def sample():
    x = np.array([705_000, 705_100, 705_250.])
    y = np.array([3_983_000, 3_983_200, 3_983_250.])
    radius = np.array([18., 20., 25.])
    height = np.array([13., 17., np.nan])
    lon, lat = TO_LON_LAT.transform(x, y)
    measured = gpd.GeoDataFrame({
        "tank_id": ["gt1", "gt2", "gt3"],
        "center_x": x, "center_y": y, "center_lon": lon, "center_lat": lat,
        "radius_m": radius, "rim_height_m": height, "ground_elev_m": [275., 277., 274.],
        "rim_elev_m": [288., 294., np.nan],
        "shell_capacity_bbl": np.pi * radius**2 * height * BARRELS_PER_M3,
        "roof_type": [registry.ROOFS[0], registry.ROOFS[1], registry.ROOFS[0]],
        "confidence": [None, None, None], "naip_year": [2023] * 3, "circularity": [0.98] * 3,
        "qa_flags": ['["lidar_naip_year_mismatch"]', '[]', '["unresolved_deck_vs_rim"]'],
    }, geometry=[Point(e, n).buffer(r, quad_segs=64) for e, n, r in zip(x, y, radius)], crs=METRIC_CRS)
    reviewed = measured[["tank_id", "roof_type", "naip_year", "geometry"]].assign(
        source="synthetic", source_item_ids=None, osm_ids=None, review_date="2026-11-25")
    detections = reviewed.iloc[:2][["roof_type", "geometry"]].assign(
        detection_id=["auto1", "auto2"], confidence=[0.91, 0.82])
    matches = registry.match_detections(reviewed, detections)
    tanks, rows = registry.assemble_registry(reviewed, measured, matches, active_2025=True)
    return tanks, {"tanks": rows}


def test_registry_round_trip(sample, tmp_path):
    tanks, diagnostics = sample
    registry.write_registry(tanks, diagnostics, tmp_path, expected_count=3)
    result = registry.validate_exports(tmp_path, expected_count=3)
    assert result.confidence.iloc[:2].to_list() == [0.91, 0.82]
    assert result.lidar_qa_status.to_list() == ["measured_with_flags", "measured", "unresolved"]
    document = json.loads((tmp_path / f"{registry.NAME}.geojson").read_text("utf-8"))
    assert document["features"][2]["properties"]["rim_height_m"] is None
    assert document["features"][2]["properties"]["confidence"] is None
    assert document["features"][2]["properties"]["active_2025"] is True
    assert diagnostics["tanks"][2]["qa_flags"] == ["unresolved_deck_vs_rim"]


@pytest.mark.parametrize(("column", "bad", "message"), [
    ("tank_id", "gt2", "unique"),
    ("ground_elev_m", np.nan, "Null"),
    ("radius_m", 200, "radius_m"),
    ("rim_height_m", 28, "rim_height_m"),
    ("shell_capacity_bbl", 300_000, "pi"),
    ("circularity", 1.1, "circularity"),
    ("lidar_qa_status", "unresolved", "together"),
])
def test_registry_rejects_inconsistent_records(sample, column, bad, message):
    tanks, _ = sample
    tanks.loc[0, column] = bad
    with pytest.raises(ValueError, match=message):
        registry.validate_registry(tanks, METRIC_CRS, expected_count=3)


def test_registry_rejects_wrong_count_crs_and_multipart(sample):
    tanks, _ = sample
    with pytest.raises(ValueError, match="431"):
        registry.validate_registry(tanks, METRIC_CRS)
    with pytest.raises(ValueError, match="CRS"):
        registry.validate_registry(tanks, registry.WGS84, expected_count=3)
    tanks.loc[0, "geometry"] = MultiPolygon([tanks.geometry.iloc[0]])
    with pytest.raises(ValueError, match="single-part"):
        registry.validate_registry(tanks, METRIC_CRS, expected_count=3)


def test_confidence_assignment_prefers_more_distinct_matches():
    reviewed = gpd.GeoDataFrame({"tank_id": ["A", "B"]},
                                geometry=[box(0, 0, 7, 1), box(7, 0, 10, 1)], crs=METRIC_CRS)
    detections = gpd.GeoDataFrame(
        {"detection_id": ["X", "Y"], "roof_type": registry.ROOFS, "confidence": [0.9, 0.7]},
        geometry=[box(1, 0, 10, 1), box(0, 0, 3, 1)], crs=METRIC_CRS)
    assert registry.match_detections(reviewed, detections).detection_id.to_dict() == {"A": "Y", "B": "X"}


def synthetic_benchmark(sample):
    tanks, diagnostics = sample
    auto = pd.DataFrame({"tank_id": ["auto1", "auto2", "auto3"],
                         "roof_type": [registry.ROOFS[0], registry.ROOFS[1], registry.ROOFS[1]],
                         "shell_capacity_bbl": [tanks.shell_capacity_bbl[0] * 1.1, np.nan, 8000]})
    eia = {"net_available_shell_capacity_bbl": 97_742_000, "working_capacity_bbl": 78_410_000,
           "survey_date": "2024-03-31", "source_url": "https://www.eia.gov/petroleum/storagecapacity/"}
    return compare_capacity(tanks, auto, diagnostics, eia)


def test_benchmark_counts_nulls_and_paired_delta(sample):
    benchmark = synthetic_benchmark(sample)
    auto = benchmark["automated_yolo"]
    assert auto["tank_count"] == 3 and auto["measured_count"] == 2
    assert auto["by_roof_type"][registry.ROOFS[1]]["unresolved_count"] == 1
    assert not benchmark["both_inventories_fully_measured"]
    assert benchmark["matched_pairs_with_both_heights"]["count"] == 1
    assert benchmark["matched_pairs_with_both_heights"]["automated_vs_verified_delta_pct"] == pytest.approx(10)
    assert benchmark["eia"]["net_available_shell_million_bbl"] == 97.742
    assert benchmark["automated_vs_verified_measured_delta_pct"] < 0


def test_report_discloses_measured_denominators(sample):
    tanks, qa = sample
    for row in qa["tanks"]:
        row.update(fit_iou=0.999, height_sensitivity_m=0.3, lidar_acquisition_start="2022-12-31",
                   lidar_acquisition_end="2022-12-31")
    qa["m3_full_scene"] = {"matched": 2, "match_iou_min": 0.3}
    metrics = {
        "mask": {"mAP50": 0.9333, "mAP50-95": 0.8280},
        "box": {"mAP50": 0.9333, "mAP50-95": 0.80366},
        "roof_confusion_matrix": {"counts": [[99, 2, 18], [0, 6, 17], [0, 0, 0]]},
    }
    report = publication.report_markdown(tanks, qa, synthetic_benchmark(sample), metrics, metrics)
    assert "1** verified rims have null height and capacity" in report
    assert "1 matched pairs with both capacities" in report
    assert "measured GT denominator" in report
    assert "2022-12-31" in report


def test_figures_have_png_metadata_at_publication_resolution(sample, tmp_path):
    tanks, _ = sample
    blind = {"mask": {"mAP50": 0.9333, "mAP50-95": 0.8280}, "roof_confusion_matrix": {
        "labels": [*registry.ROOFS, "background"], "counts": [[99, 2, 18], [0, 6, 17], [0, 0, 0]],
    }}
    jobs = ((publication.hero_map, tanks), (publication.geometry_distributions, tanks),
            (publication.capacity_chart, synthetic_benchmark(sample)), (publication.detection_chart, blind))
    for (render, data), name in zip(jobs, publication.FIGURES):
        output = tmp_path / name
        render(data, output)
        with output.open("rb") as stream:
            assert stream.read(8) == b"\x89PNG\r\n\x1a\n"
            assert stream.read(8) == b"\x00\x00\x00\x0dIHDR"
            width, height = struct.unpack(">II", stream.read(8))
            assert width >= 2000 and height >= 1200
            assert b"pHYs" + struct.pack(">IIB", 11811, 11811, 1) in stream.read(512)
