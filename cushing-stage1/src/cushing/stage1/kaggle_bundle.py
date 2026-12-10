"""Package the signed-off Cushing train, held-out test, and inference data for Kaggle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import geopandas as gpd
import yaml

from . import dataset_export as dataset
from .common import ROOT, resource_path, sha256
from .label_bundle import read_json, write_rgb
from .stitched_inference import CRS, INFERENCE_MANIFEST, ROOF_CLASSES, YEAR

TRAIN_MANIFEST = "cushing-m3-train.json"
TEST_MANIFEST = "cushing-m3-test.json"
ARCHIVES = ("cushing-m3-train.zip", "cushing-m3-test.zip", "cushing-m3-inference.zip")
COUNTS = {
    "train": (224, 33, 310, 257, 53),
    "val": (23, 3, 44, 35, 9),
    "test": (25, 3, 46, 41, 5),
}


def check_counts(split, stats):
    actual = (stats["chips"], stats["background_chips"], stats["unique_tanks"],
              *(stats["classes"][name] for name in ROOF_CLASSES.values()))
    if actual != COUNTS[split]:
        raise ValueError(f"{split} counts {actual} differ from the Milestone 2 sign-off {COUNTS[split]}.")


def review_entries(chips, split_manifest, footprints, review):
    """Materialize only the fixed test chip IDs from the Phase 2B holdout."""
    reserved = sorted(chip_id for chip_id, split in split_manifest["planned_chips"].items()
                      if split == "test")
    indexed = chips.set_index("chip_id", drop=False)
    if (footprints.crs != chips.crs or not footprints.chip_id.is_unique
            or set(footprints.chip_id) != set(reserved) or not set(reserved).issubset(indexed.index)):
        raise ValueError("The test_review.gpkg footprints and split-manifest.json disagree.")
    tanks = dataset.check_review(review)
    entries = []
    for chip_id in reserved:
        row = indexed.loc[chip_id]
        footprint = footprints.loc[footprints.chip_id.eq(chip_id), "geometry"].iloc[0]
        if not row.geometry.equals(footprint):
            raise ValueError(f"Reserved footprint differs from the inference inventory for {chip_id}.")
        found = dataset.overlaps(tanks, row.geometry)
        labels, masks = dataset.clipped_view(row.geometry, found, split_manifest["min_visible_ratio"],
                                            split_manifest["min_visible_area_m2"])
        if (found and not labels) or any(tank.roof_type not in ROOF_CLASSES.values() for tank in labels):
            raise ValueError(f"Unexpected labels for reserved chip {chip_id}.")
        entry = {"row": row, "split": "test", "tanks": labels, "masks": masks}
        if not labels:
            entry["stratum"] = "reviewed_negative"
        entries.append(entry)
    return entries


def training_records(chips, manifest, test_plan):
    records = manifest["exported_chips"]
    indexed = chips.set_index("chip_id", drop=False)
    ids = [record["chip_id"] for record in records]
    if len(ids) != len(set(ids)) or not set(ids).issubset(indexed.index):
        raise ValueError("Train/validation chip IDs must be unique and present in the inventory.")
    test_tanks = {tank.tank_id for entry in test_plan for tank in entry["tanks"]}
    training_tanks = set()
    validation_tanks = set()
    train_val_plan = []
    for record in records:
        chip_id, split = record["chip_id"], record["split"]
        if split not in ("train", "val") or manifest["planned_chips"].get(chip_id) != split:
            raise ValueError(f"Unexpected training export split for {chip_id}.")
        (training_tanks if split == "train" else validation_tanks).update(record["tank_ids"])
        train_val_plan.append({"row": indexed.loc[chip_id], "split": split, "tanks": []})
    for split, tanks in (("train", training_tanks), ("val", validation_tanks)):
        split_records = [record for record in records if record["split"] == split]
        if (len(split_records), sum(not record["tank_ids"] for record in split_records), len(tanks)) != COUNTS[split][:3]:
            raise ValueError(f"{split} export records differ from the signed-off counts.")
        check_counts(split, manifest["exported"][split])
    if training_tanks & validation_tanks or (training_tanks | validation_tanks) & test_tanks:
        raise ValueError("Tank ID leakage between train, validation and test.")
    dataset.verify_leakage([*train_val_plan, *test_plan])
    return records


def pack_training(output, source, records, split_manifest):
    data = yaml.safe_load((source / "data.yaml").read_text(encoding="utf-8"))
    if data != {"train": "images/train", "val": "images/val", "names": ROOF_CLASSES}:
        raise ValueError("Expected the signed-off two-class train/val YAML.")
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(source / "data.yaml", "data.yaml")
        for record in records:
            chip_id, split = record["chip_id"], record["split"]
            for directory, suffix, key in (("images", "tif", "image_sha256"),
                                           ("labels", "txt", "label_sha256")):
                relative = f"{directory}/{split}/{chip_id}.{suffix}"
                file = source / relative
                if sha256(file) != record[key]:
                    raise ValueError(f"Phase 2B export checksum changed for {relative}.")
                compression = ZIP_STORED if directory == "images" else ZIP_DEFLATED
                archive.write(file, relative, compress_type=compression)
        archive.writestr(TRAIN_MANIFEST, json.dumps({
            "year": YEAR, "seed": split_manifest["seed"], "classes": ROOF_CLASSES,
            "splits": {split: split_manifest["exported"][split] for split in ("train", "val")},
            "chips": records,
        }, indent=2))
        for relative in ("requirements-gpu.txt", "requirements-gpu-train.txt",
                         "notebooks/yolo26_train.py", "src/cushing/stage1/stitched_inference.py"):
            archive.write(resource_path(relative), Path(relative).name)


def pack_test(output, folder, entries, split_manifest):
    check_counts("test", dataset.split_summary(entries)["test"])
    dropped = {}
    images = dataset.export_images(folder, entries, dropped, split_manifest["max_background_ratio"])
    if len(images) != len(entries):
        raise ValueError(f"Reserved test chips failed pixel QA: {dropped}")
    records = dataset.write_labels(folder, images, {name: key for key, name in ROOF_CLASSES.items()})
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for record in records:
            chip_id = record["chip_id"]
            image, label = f"images/test/{chip_id}.tif", f"labels/test/{chip_id}.txt"
            archive.write(folder / image, image, compress_type=ZIP_STORED)
            archive.write(folder / label, label)
        # Ultralytics requires these keys even when validating split='test'.
        archive.writestr("test.yaml", yaml.safe_dump({
            "train": None, "val": None, "test": "images/test", "names": ROOF_CLASSES,
        }, sort_keys=False))
        archive.writestr(TEST_MANIFEST, json.dumps({
            "year": YEAR, "classes": ROOF_CLASSES, "chip_count": len(records), "chips": records,
            "use": "post_training_evaluation_only",
            "label_source": "cushing_2023_reviewed_final.gpkg:reviewed_tanks",
        }, indent=2))


def pack_inference(output, scratch, chips, qa):
    records = []
    rgb = scratch / "rgb.tif"
    with ZipFile(output, "w", compression=ZIP_STORED) as archive:
        for row in chips.sort_values("chip_id").itertuples(index=False):
            path = f"rgb/{row.chip_id}.tif"
            write_rgb(row, rgb)
            archive.write(rgb, path)
            records.append({
                "chip_id": row.chip_id, "rgb_path": path, "affine": json.loads(row.affine),
                "width": int(row.width), "height": int(row.height), "valid_fraction": row.valid_fraction,
                "source_chip_sha256": row.sha256, "source_item_ids": json.loads(row.source_item_ids),
            })
        archive.writestr(INFERENCE_MANIFEST, json.dumps({
            "year": YEAR, "crs": CRS, "chip_count": len(records), "overlap_px": qa["overlap_px"],
            "stride_px": qa["stride_px"], "resolution_m": qa["resolution_m"], "chips": records,
        }, indent=2), compress_type=ZIP_DEFLATED)


def package(output):
    source = ROOT / "data/processed/m2b/yolo_cushing_2023"
    ground_truth = ROOT / "data/processed/m2a/cushing_2023_reviewed_final.gpkg"
    chip_index = ROOT / "manifests/chips-2023.gpkg"
    manifest = read_json(source / "split-manifest.json")
    if (manifest["seed"] != 7 or not manifest["include_reviewed_negatives"] or not manifest["test_reserved"]
            or manifest["year"] != YEAR or manifest["crs"] != CRS
            or manifest["leakage_checks"] != {"shared_tank_ids": 0, "overlapping_chip_footprints": 0}
            or manifest["classes"] != {str(key): value for key, value in ROOF_CLASSES.items()}):
        raise ValueError("Expected the signed-off seed-7 Phase 2B export with reserved test chips.")
    for key, path in (("labels", ground_truth), ("chip_index", chip_index)):
        if sha256(path) != manifest["inputs_sha256"][key]:
            raise ValueError(f"Phase 2B input checksum changed for {path}.")
    qa = read_json(ROOT / "manifests/chips-2023-qa.json")
    chips = gpd.read_file(chip_index, layer="chips")
    if (chips.crs is None or chips.crs.to_epsg() != 32614 or len(chips) != qa["chip_count"]
            or set(chips.year) != {YEAR} or set(chips.width) != {qa["chip_size"]}
            or set(chips.height) != {qa["chip_size"]} or not chips.chip_id.is_unique
            or not chips.chip_id.str.fullmatch(r"2023_r[0-9]+_c[0-9]+").all()
            or qa["overlap_px"] != qa["chip_size"] - qa["stride_px"] or qa["overlap_px"] <= 0):
        raise ValueError("The full 2023 metric chip inventory and overlap audit disagree.")
    footprints = gpd.read_file(source / "test_review.gpkg", layer="test_chips")
    review = gpd.read_file(ground_truth, layer=dataset.REVIEW_LAYER)
    test_plan = review_entries(chips, manifest, footprints, review)
    records = training_records(chips, manifest, test_plan)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".m3-kaggle-", dir=output.parent) as work:
        scratch = Path(work)
        staged = scratch / "bundles"
        staged.mkdir()
        train, test, inference = (staged / name for name in ARCHIVES)
        pack_training(train, source, records, manifest)
        pack_test(test, scratch / "test", test_plan, manifest)
        pack_inference(inference, scratch, chips, qa)
        staged.rename(output)
    print(json.dumps({name: {"path": str(output / name), "bytes": (output / name).stat().st_size}
                      for name in ARCHIVES}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/m3/kaggle",
                        help="Fresh directory for the three Kaggle archives")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory.")
    package(args.output.resolve())


if __name__ == "__main__":
    main()
