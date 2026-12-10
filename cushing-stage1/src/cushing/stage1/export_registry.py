"""Validate and export the signed-off Cushing M2A and revised M4 registry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.optimize import linear_sum_assignment

from .build_3d_tanks import OUTPUT_LAYER
from .circle_fit import METRIC_CRS, TO_LON_LAT
from .common import ROOT, resource_path, save_json, sha256
from .lidar_height import BARRELS_PER_M3, FLOATING

PROCESSED = ROOT / "data/processed"
FINAL = ROOT / "data/final"
REPORTS = ROOT / "reports"
REVIEWED = PROCESSED / "m2a/cushing_2023_reviewed_final.gpkg"
M4_REVISED = PROCESSED / "m4/cushing_2023_m2a_3d_revised.gpkg"
M3_RUN = PROCESSED / "m3/cushing-m3"
DETECTIONS = PROCESSED / "cushing_2023_yolo_detections.gpkg"
DIFFERENCES = PROCESSED / "m3/yolo_vs_gt_diff.gpkg"
AUDIT = resource_path("manifests/qgis-visual-signoff.json")
NAME = "cushing_tanks_3d"
YOLO_LAYER = "tank_detections"
YOLO_RELEASE_SHA256 = "3458740b3d7b9f1a2f213787c8bcd7697b224f44d4cd02cba848cad9b3c2f49d"
GT_COUNT, YOLO_COUNT = 431, 434
MATCH_IOU = 0.30
WGS84 = "EPSG:4326"
ROOFS = (FLOATING, "fixed_or_domed_roof")
MISSING_HEIGHT_FLAGS = {
    "sparse_rim_support", "inconsistent_rim_sectors", "unresolved_deck_vs_rim",
    "unresolved_low_rim",
}
COLUMNS = (
    "tank_id", "geometry", "center_lon", "center_lat", "radius_m", "rim_height_m",
    "ground_elev_m", "shell_capacity_bbl", "roof_type", "confidence", "naip_year",
    "circularity", "active_2025", "lidar_qa_status",
)
METRIC_COLUMNS = ("center_x", "center_y")
BOUNDS = {
    "center_lon": (-180, 180), "center_lat": (-90, 90), "radius_m": (2, 75),
    "ground_elev_m": (150, 400), "rim_height_m": (5, 25),
    "shell_capacity_bbl": (100, 3_000_000), "circularity": (0, 1), "confidence": (0, 1),
}
NULLABLE = {"rim_height_m", "shell_capacity_bbl", "confidence"}
QA_STATUSES = ("measured", "measured_with_flags", "unresolved")


def detection_source():
    organized = M3_RUN / "yolo26s-seg/baseline/full" / DETECTIONS.name
    return DETECTIONS if DETECTIONS.is_file() else organized


def match_detections(reviewed, detections):
    """Maximize one-to-one matches at the signed-off polygon IoU threshold."""
    gt = reviewed.sort_values("tank_id")
    auto = detections.sort_values("detection_id").to_crs(gt.crs)
    i, j = auto.sindex.query(gt.geometry, predicate="intersects")
    left, right = gt.geometry.array[i], auto.geometry.array[j]
    intersection = shapely.area(shapely.intersection(left, right))
    iou = intersection / (shapely.area(left) + shapely.area(right) - intersection)
    scores = np.zeros((len(gt), len(auto)))
    scores[i, j] = iou
    # The bonus gives one extra match priority over any increase in summed IoU.
    eligible = scores >= MATCH_IOU
    gain = np.where(eligible, min(scores.shape) + 1 + scores, 0)
    rows, cols = linear_sum_assignment(gain, maximize=True)
    keep = eligible[rows, cols]
    rows, cols = rows[keep], cols[keep]
    return pd.DataFrame({
        "tank_id": gt.tank_id.to_numpy()[rows],
        "detection_id": auto.detection_id.to_numpy()[cols],
        "detection_confidence": auto.confidence.to_numpy()[cols],
        "detected_roof_type": auto.roof_type.to_numpy()[cols],
        "detection_iou": scores[rows, cols],
    }).set_index("tank_id")


def validate_registry(tanks, crs, *, expected_count=GT_COUNT, unmatched_count=1):
    """Check the exact format-specific schema and physical consistency."""
    metric = crs == METRIC_CRS
    columns = set(COLUMNS + METRIC_COLUMNS if metric else COLUMNS)
    if tanks.crs is None or tanks.crs.to_epsg() != int(crs.split(":")[1]):
        raise ValueError(f"Expected registry CRS {crs}, got {tanks.crs}.")
    if set(tanks) != columns or tanks.geometry.name != "geometry":
        raise ValueError(f"Unexpected registry columns: {set(tanks) ^ columns}")
    if len(tanks) != expected_count:
        raise ValueError(f"Expected {expected_count} registry rows, got {len(tanks)}.")
    required = sorted(columns - NULLABLE)
    if tanks[required].isna().any().any():
        raise ValueError("Null in a required registry column.")
    if (not tanks.tank_id.is_unique
            or not tanks.tank_id.map(lambda value: isinstance(value, str) and bool(value.strip())).all()):
        raise ValueError("Tank IDs must be unique nonempty strings.")
    if (not tanks.geom_type.eq("Polygon").all() or not tanks.is_valid.all()
            or tanks.is_empty.any() or tanks.has_z.any()):
        raise ValueError("Expected valid, nonempty 2D single-part polygons.")
    if (not tanks.roof_type.isin(ROOFS).all() or not pd.api.types.is_integer_dtype(tanks.naip_year)
            or not tanks.naip_year.eq(2023).all()):
        raise ValueError("Unexpected roof class or primary NAIP year.")
    if not pd.api.types.is_bool_dtype(tanks.active_2025):
        raise ValueError("active_2025 must be boolean.")
    if not tanks.lidar_qa_status.isin(QA_STATUSES).all():
        raise ValueError("Invalid LiDAR QA status.")
    if tanks.confidence.isna().sum() != unmatched_count:
        raise ValueError(f"Expected {unmatched_count} missing model confidences.")
    for field, (low, high) in BOUNDS.items():
        values = tanks[field].dropna()
        if (not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)
                or not values.between(low, high).all()):
            raise ValueError(f"{field} must be numeric and in [{low}, {high}].")
    missing = tanks.rim_height_m.isna()
    if not missing.equals(tanks.shell_capacity_bbl.isna()) or not missing.equals(
        tanks.lidar_qa_status.eq("unresolved")
    ):
        raise ValueError("Unresolved LiDAR rows must have null height and capacity together.")
    known = tanks.loc[~missing]
    expected = np.pi * known.radius_m**2 * known.rim_height_m * BARRELS_PER_M3
    if not np.allclose(known.shell_capacity_bbl, expected, rtol=1e-6, atol=0.01):
        raise ValueError("Shell capacity disagrees with pi * r² * h.")
    if metric:
        lon, lat = TO_LON_LAT.transform(tanks.center_x.to_numpy(), tanks.center_y.to_numpy())
        centroid = tanks.geometry.centroid
        if (not np.allclose(lon, tanks.center_lon, atol=1e-8, rtol=0)
                or not np.allclose(lat, tanks.center_lat, atol=1e-8, rtol=0)
                or not np.allclose(centroid.x, tanks.center_x, atol=0.001, rtol=0)
                or not np.allclose(centroid.y, tanks.center_y, atol=0.001, rtol=0)):
            raise ValueError("Fitted polygon centers disagree with the recorded coordinates.")
        expected_area = np.pi * tanks.radius_m**2
        if not np.allclose(tanks.area, expected_area, rtol=0.001, atol=0):
            raise ValueError("Fitted polygon areas disagree with the recorded radii.")


def assemble_registry(reviewed, m4, matches, active_2025):
    """Join verified roof labels and M4 geometry by physical ID."""
    gt = reviewed.set_index("tank_id")
    measured = m4.set_index("tank_id").sort_index()
    if not gt.index.is_unique or not measured.index.is_unique:
        raise ValueError("M2A and M4 require unique tank IDs.")
    if set(gt.index) != set(measured.index):
        raise ValueError("Accepted M2A and M4 tank ID sets differ.")
    gt = gt.reindex(measured.index)
    for field in ("roof_type", "naip_year"):
        if not gt[field].eq(measured[field]).all():
            raise ValueError(f"M2A and M4 disagree on {field}.")
    known = measured.loc[measured.rim_height_m.notna()]
    if not np.allclose(known.rim_elev_m - known.ground_elev_m, known.rim_height_m, atol=1e-6, rtol=0):
        raise ValueError("M4 rim height disagrees with rim and ground elevations.")
    flags = measured.qa_flags.map(json.loads)
    if not flags.map(lambda value: isinstance(value, list) and
                    all(isinstance(flag, str) and flag for flag in value)).all():
        raise ValueError("M4 qa_flags must contain arrays of flag names.")
    missing = measured.rim_height_m.isna()
    if not flags.loc[missing].map(lambda value: bool(MISSING_HEIGHT_FLAGS.intersection(value))).all():
        raise ValueError("Unresolved verified heights need an explicit M4 QA reason.")

    tanks = measured.copy()
    tanks["confidence"] = matches.reindex(tanks.index)["detection_confidence"].astype(float)
    tanks["active_2025"] = active_2025
    tanks["lidar_qa_status"] = np.where(missing, "unresolved",
                                      np.where(flags.map(bool), "measured_with_flags", "measured"))
    tanks = tanks.reset_index()[list(COLUMNS + METRIC_COLUMNS)]
    diagnostics = measured.drop(columns=["geometry", "confidence"]).join(matches)
    diagnostics = diagnostics.join(gt[["source", "source_item_ids", "osm_ids", "review_date"]])
    diagnostics["qa_flags"] = flags
    diagnostics["active_2025"] = active_2025
    return tanks, json.loads(diagnostics.reset_index().to_json(orient="records", double_precision=15))


def validate_exports(folder, *, expected_count=GT_COUNT, unmatched_count=1):
    parquet = gpd.read_parquet(folder / f"{NAME}.parquet")
    geojson_path = folder / f"{NAME}.geojson"
    document = json.loads(geojson_path.read_text(encoding="utf-8"))
    if document["type"] != "FeatureCollection" or "crs" in document:
        raise ValueError("Expected an RFC 7946 FeatureCollection without a crs member.")
    properties = set(COLUMNS) - {"geometry"}
    if any(set(feature["properties"]) != properties or
           type(feature["properties"]["active_2025"]) is not bool for feature in document["features"]):
        raise ValueError("GeoJSON feature properties disagree with the registry schema.")
    geojson = gpd.read_file(geojson_path)
    for frame, crs in ((parquet, METRIC_CRS), (geojson, WGS84)):
        validate_registry(frame, crs, expected_count=expected_count, unmatched_count=unmatched_count)
    if not geojson.geometry.map(lambda geom: geom.exterior.is_ccw and
                               all(not ring.is_ccw for ring in geom.interiors)).all():
        raise ValueError("GeoJSON rings must follow the RFC 7946 right-hand rule.")
    left = parquet.set_index("tank_id").sort_index()
    right = geojson.set_index("tank_id").sort_index()
    shared = sorted(properties - {"tank_id"})
    pd.testing.assert_frame_equal(left[shared], right[shared],
                                  check_dtype=False, atol=1e-9, rtol=1e-9)
    error = shapely.hausdorff_distance(left.geometry.array, right.to_crs(METRIC_CRS).geometry.array)
    if not np.all(error < 0.001):
        raise ValueError("GeoJSON and GeoParquet differ by at least 1 mm after reprojection.")
    return parquet


def write_registry(tanks, diagnostics, folder, *, expected_count=GT_COUNT, unmatched_count=1):
    validate_registry(tanks, METRIC_CRS, expected_count=expected_count, unmatched_count=unmatched_count)
    folder.mkdir(parents=True, exist_ok=True)
    parquet, geojson, qa = f"{NAME}.parquet", f"{NAME}.geojson", f"{NAME}_qa.json"
    with TemporaryDirectory(prefix=".m5-registry-", dir=folder) as work:
        staged = Path(work)
        tanks.to_parquet(staged / parquet, index=False, schema_version="1.0.0")
        geographic = tanks[list(COLUMNS)].to_crs(WGS84)
        geographic.to_file(staged / geojson, driver="GeoJSON", engine="pyogrio", index=False,
                           layer_options={"RFC7946": "YES", "COORDINATE_PRECISION": "9"})
        validate_exports(staged, expected_count=expected_count, unmatched_count=unmatched_count)
        diagnostics["export_sha256"] = {name: sha256(staged / name) for name in (parquet, geojson)}
        save_json(staged / qa, diagnostics)
        for name in (parquet, geojson, qa):
            (staged / name).replace(folder / name)


def load_export_audit(path):
    audit = json.loads(path.read_text(encoding="utf-8"))
    if (audit["primary_naip_year"], audit["audit_naip_year"]) != (2023, 2025):
        raise ValueError("Unexpected NAIP audit years.")
    observation = next((value for value in audit["observations"]
                        if value.startswith("Tank counts match 1-for-1 from 2023 to 2025.")), None)
    if observation is None:
        raise ValueError("The NAIP audit does not record the one-for-one persistence finding.")
    return {
        "source": path.relative_to(ROOT).as_posix(), "recorded_date": audit["recorded_date"],
        "observation": observation,
        "active_2025_definition": "Rim present in the 2025 NAIP audit. Operating status was not surveyed.",
        "assignment": "All verified rims inherit the signed-off aggregate one-for-one finding.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m4", type=Path, default=M4_REVISED, help="Verified M4 tanks_3d GeoPackage")
    parser.add_argument("--require-all-heights", action="store_true",
                        help="Require measured heights and capacities for all 431 verified rims")
    args = parser.parse_args(argv)

    reviewed = gpd.read_file(REVIEWED, layer="reviewed_tanks", where="review_status = 'accepted'")
    m4 = gpd.read_file(args.m4, layer=OUTPUT_LAYER)
    detection_path = detection_source()
    if sha256(detection_path) != YOLO_RELEASE_SHA256:
        raise ValueError("Raw YOLO checksum differs from the Milestone 3 sign-off.")
    detections = gpd.read_file(detection_path, layer=YOLO_LAYER)
    if (len(detections) != YOLO_COUNT or not detections.detection_id.is_unique
            or detections.detection_id.isna().any()):
        raise ValueError("Expected the 434 distinct signed-off YOLO detections.")
    matches = match_detections(reviewed, detections)
    unmatched_gt = set(reviewed.tank_id) - set(matches.index)
    unmatched_yolo = set(detections.detection_id) - set(matches.detection_id)
    audited_gt = set(gpd.read_file(DIFFERENCES, layer="gt_only", columns=["tank_id"],
                                   ignore_geometry=True).tank_id)
    audited_yolo = set(gpd.read_file(DIFFERENCES, layer="yolo_only", columns=["detection_id"],
                                     ignore_geometry=True).detection_id)
    if (len(unmatched_gt), len(unmatched_yolo)) != (1, 4) or (unmatched_gt, unmatched_yolo) != (
        audited_gt, audited_yolo
    ):
        raise ValueError("Recomputed confidence crosswalk disagrees with the signed-off M3 audit.")
    audit = load_export_audit(AUDIT)
    tanks, rows = assemble_registry(reviewed, m4, matches, active_2025=True)
    unresolved = int(tanks.rim_height_m.isna().sum())
    if args.require_all_heights and unresolved:
        parser.error(f"{unresolved} verified rims still lack a defensible M4 height.")
    mismatch = tanks.set_index("tank_id").loc[matches.index, "roof_type"].ne(matches.detected_roof_type)
    if int(mismatch.sum()) != 5:
        raise ValueError("Recomputed roof disagreements differ from the signed-off M3 audit.")
    diagnostics = {
        "sources": {name: {"file": path.resolve().relative_to(ROOT).as_posix()
                           if path.resolve().is_relative_to(ROOT) else path.name, "sha256": sha256(path)}
                    for name, path in (("m2a", REVIEWED), ("m4", args.m4),
                                       ("yolo", detection_path), ("m3_differences", DIFFERENCES),
                                       ("naip_audit", AUDIT))},
        "naip_audit": audit,
        "m3_full_scene": {"match_iou_min": MATCH_IOU, "matched": len(matches),
                          "gt_only": sorted(unmatched_gt), "yolo_only": sorted(unmatched_yolo),
                          "roof_disagreements": int(mismatch.sum())},
        "tanks": rows,
    }
    write_registry(tanks, diagnostics, FINAL)
    print(json.dumps({"verified_rims": len(tanks), "unresolved_heights": unresolved,
                      "matched_confidences": len(matches), "output_folder": str(FINAL)}))


if __name__ == "__main__":
    main()
