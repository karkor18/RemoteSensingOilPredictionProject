"""Run the M4 pipeline on the raw stitched YOLO detections and compare capacity."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import pandas as pd

from .build_3d_tanks import DEFAULT_CACHE, build_tanks, read_footprints, tank_progress, write_tanks
from .circle_fit import METRIC_CRS
from .common import ROOT, resource_path, save_json, sha256
from .export_registry import (
    FINAL, NAME, REPORTS, ROOFS, YOLO_COUNT, YOLO_LAYER, detection_source, validate_registry,
)
from .lidar_height import EptSource

BENCHMARK = REPORTS / "m5_auto_vs_gt_benchmark.json"
AUTO_FILE = FINAL / "cushing_yolo_3d_benchmark.parquet"
EIA_SOURCE = resource_path("manifests/eia-benchmark.json")
MILLION = 1_000_000


def capacity_summary(tanks):
    """Count unresolved rows explicitly and sum only measured shell volumes."""
    if not tanks.roof_type.isin(ROOFS).all():
        raise ValueError("Unexpected roof class in a capacity comparison.")

    def summarize(rows):
        volumes = rows.shell_capacity_bbl
        total = volumes.sum(min_count=1)
        return {
            "tank_count": len(rows), "measured_count": int(volumes.count()),
            "unresolved_count": int(volumes.isna().sum()),
            "shell_capacity_million_bbl": float(total / MILLION) if pd.notna(total) else None,
        }

    return {**summarize(tanks), "by_roof_type": {
        roof: summarize(tanks.loc[tanks.roof_type.eq(roof)]) for roof in ROOFS
    }}


def percent_delta(auto, reference):
    return 100 * (auto - reference) / reference if auto is not None and reference else None


def compare_capacity(gt, auto, diagnostics, eia):
    gt_summary, auto_summary = capacity_summary(gt), capacity_summary(auto)
    gt_total = gt_summary["shell_capacity_million_bbl"]
    auto_total = auto_summary["shell_capacity_million_bbl"]
    crosswalk = pd.DataFrame(diagnostics["tanks"])[["tank_id", "detection_id"]].dropna()
    pairs = (crosswalk.merge(gt[["tank_id", "shell_capacity_bbl"]], on="tank_id", validate="one_to_one")
             .merge(auto[["tank_id", "shell_capacity_bbl"]], left_on="detection_id", right_on="tank_id",
                    validate="one_to_one", suffixes=("_gt", "_auto")))
    if len(pairs) != len(crosswalk):
        raise ValueError("Benchmark IDs do not cover the canonical YOLO crosswalk.")
    paired = pairs.dropna(subset=["shell_capacity_bbl_gt", "shell_capacity_bbl_auto"])
    gt_paired = paired.shell_capacity_bbl_gt.sum() / MILLION if len(paired) else None
    auto_paired = paired.shell_capacity_bbl_auto.sum() / MILLION if len(paired) else None
    shell = eia["net_available_shell_capacity_bbl"] / MILLION
    working = eia["working_capacity_bbl"] / MILLION
    return {
        "human_verified": gt_summary, "automated_yolo": auto_summary,
        "eia": {"survey_date": eia["survey_date"], "source_url": eia["source_url"],
                "net_available_shell_million_bbl": shell, "working_million_bbl": working,
                "approximate_shell_context_million_bbl": 90,
                "tank_count": None, "by_roof_type": None},
        "automated_vs_verified_measured_delta_pct": percent_delta(auto_total, gt_total),
        "gt_vs_eia_net_available_shell_delta_pct": percent_delta(gt_total, shell),
        "auto_vs_eia_net_available_shell_delta_pct": percent_delta(auto_total, shell),
        "matched_pairs_with_both_heights": {
            "count": len(paired), "gt_million_bbl": gt_paired, "auto_million_bbl": auto_paired,
            "automated_vs_verified_delta_pct": percent_delta(auto_paired, gt_paired),
        },
        "both_inventories_fully_measured": not (
            gt_summary["unresolved_count"] or auto_summary["unresolved_count"]),
        "capacity_basis": "Sum of M4-measured pi * r^2 * h volumes. Unresolved capacities remain null.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--smoke", type=int, choices=range(1, 4), metavar="N",
                        help="Try the first 1–3 detections with local cached EPT only")
    args = parser.parse_args(argv)

    source_path = detection_source()
    raw, layer = read_footprints(source_path, YOLO_LAYER, accepted_only=False)
    if len(raw) != YOLO_COUNT or not raw.detection_id.is_unique or raw.detection_id.isna().any():
        raise ValueError("Expected all 434 distinct raw stitched detections.")
    if not raw.roof_type.isin(ROOFS).all() or not raw.naip_year.eq(2023).all():
        raise ValueError("Unexpected roof class or NAIP year in the raw YOLO release.")
    source = EptSource(args.cache_dir, cache_only=args.cache_only or args.smoke is not None)
    if args.smoke is not None:
        auto, flags = build_tanks(raw, layer, source, limit=args.smoke, progress=tank_progress)
        smoke_path = FINAL / "smoke" / AUTO_FILE.name
        write_tanks(auto, smoke_path)
        print(json.dumps({"smoke_output": str(smoke_path), "results": capacity_summary(auto),
                          "qa_flag_counts": dict(flags)}))
        return

    gt_path = FINAL / f"{NAME}.parquet"
    qa_path = FINAL / f"{NAME}_qa.json"
    qa_bytes = qa_path.read_bytes()
    diagnostics = json.loads(qa_bytes)
    qa_digest = hashlib.sha256(qa_bytes).hexdigest()
    gt_digest, raw_digest = sha256(gt_path), sha256(source_path)
    if (gt_digest != diagnostics["export_sha256"][gt_path.name]
            or raw_digest != diagnostics["sources"]["yolo"]["sha256"]):
        raise ValueError("Canonical registry, QA receipt, or raw YOLO input changed. Rerun the exporter.")
    gt = gpd.read_parquet(gt_path)
    validate_registry(gt, METRIC_CRS)
    ept = source.provenance()
    for key in ("lidar_project", "lidar_vertical_reference_sha256"):
        if {row[key] for row in diagnostics["tanks"]} != {ept[key]}:
            raise ValueError(f"Benchmark EPT configuration differs from canonical M4 {key}.")
    auto, flags = build_tanks(raw, layer, source, progress=tank_progress)
    if flags["ept_read_failed"]:
        raise RuntimeError(f"EPT reads failed for {flags['ept_read_failed']} tanks. Rerun to reuse cached tiles.")
    eia_bytes = EIA_SOURCE.read_bytes()
    report = compare_capacity(gt, auto, diagnostics, json.loads(eia_bytes))
    report["automated_lidar_qa_flag_counts"] = dict(flags)
    BENCHMARK.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".m5-benchmark-", dir=FINAL) as work:
        staged = Path(work) / AUTO_FILE.name
        write_tanks(auto, staged)
        report["inputs_sha256"] = {"registry": gt_digest, "registry_qa": qa_digest, "raw_yolo": raw_digest,
                                   "eia_manifest": hashlib.sha256(eia_bytes).hexdigest()}
        report["automated_output_sha256"] = sha256(staged)
        staged.replace(AUTO_FILE)
        save_json(BENCHMARK, report)
    print(json.dumps({"benchmark": str(BENCHMARK), "automated_output": str(AUTO_FILE),
                      "automated": report["automated_yolo"],
                      "automated_vs_verified_measured_delta_pct":
                          report["automated_vs_verified_measured_delta_pct"]}))


if __name__ == "__main__":
    main()
