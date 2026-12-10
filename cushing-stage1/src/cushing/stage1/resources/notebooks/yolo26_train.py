"""Train and evaluate the Cushing YOLO26-seg model in the Kaggle GPU runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

IMGSZ = 1024
MASK_RATIO = 2
SEED = 7
AUGMENTATIONS = dict(degrees=45.0, fliplr=0.5, flipud=0.5, hsv_h=0.01, hsv_s=0.20,
                     hsv_v=0.15, translate=0.04, scale=0.10, shear=0.0, perspective=0.0,
                     mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0)


def write_metrics(path, metrics, checkpoint, split, names):
    report = {
        "split": split,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "box": {"mAP50": float(metrics.box.map50), "mAP50-95": float(metrics.box.map)},
        "mask": {"mAP50": float(metrics.seg.map50), "mAP50-95": float(metrics.seg.map)},
        "roof_confusion_matrix": {
            "matching": "box IoU (Ultralytics detection confusion matrix)",
            "labels": [names[key] for key in sorted(names)] + ["background"],
            "rows": "predicted", "columns": "ground_truth",
            "counts": metrics.confusion_matrix.matrix.astype(int).tolist(),
        },
        "per_class": metrics.summary(),
    }
    temporary = path.with_suffix(".tmp")
    encoded = json.dumps(report, indent=2, allow_nan=False, default=lambda scalar: scalar.item())
    temporary.write_text(encoded + "\n", encoding="utf-8")
    temporary.replace(path)
    print(encoded)


def evaluate(data, checkpoint, split, output, batch):
    names = yaml.safe_load(data.read_text(encoding="utf-8"))["names"]
    metrics = YOLO(str(checkpoint)).val(
        data=str(data), split=split, device=0, imgsz=IMGSZ, mask_ratio=MASK_RATIO,
        retina_masks=True, batch=batch, workers=2, plots=True, project=str(output),
        name=f"{split}_plots", exist_ok=True,
    )
    write_metrics(output / f"{split}_metrics.json", metrics, checkpoint, split, names)


def train(args):
    data = args.bundle / "data.yaml"
    manifest = json.loads((args.bundle / "cushing-m3-train.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load(data.read_text(encoding="utf-8"))
    if set(cfg) != {"train", "val", "names"} or set(manifest["splits"]) != {"train", "val"}:
        raise ValueError("Training requires a train/validation-only bundle.")
    if any(chip["split"] not in ("train", "val") for chip in manifest["chips"]):
        raise ValueError("Training bundle contains a holdout record.")
    epochs = 2 if args.smoke else args.epochs
    settings = {
        "model": args.model, "epochs": epochs, "batch": args.batch, "smoke": args.smoke,
        "imgsz": IMGSZ, "mask_ratio": MASK_RATIO, "seed": SEED, "augmentations": AUGMENTATIONS,
        "manifest_sha256": hashlib.sha256((args.bundle / "cushing-m3-train.json").read_bytes()).hexdigest(),
    }
    settings_path = args.output / "training_settings.json"
    checkpoint = args.output / "best.pt"
    if settings_path.is_file():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Training inputs changed. Choose a new run name.")
    else:
        settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    if not checkpoint.is_file():
        model = YOLO(args.model)
        model.train(
            data=str(data), project=str(args.output), name="training",
            epochs=epochs, fraction=[16, 8] if args.smoke else 1.0,
            batch=args.batch, imgsz=IMGSZ, mask_ratio=MASK_RATIO, retina_masks=True,
            device=0, workers=2, seed=SEED, deterministic=True, amp=True,
            split="val", val=True, save=True, plots=True, patience=30, **AUGMENTATIONS,
        )
        provisional = Path(model.trainer.best)
        if not provisional.is_file():
            raise RuntimeError("Training did not write best.pt.")
        temporary = checkpoint.with_suffix(".tmp")
        temporary.write_bytes(provisional.read_bytes())
        temporary.replace(checkpoint)
    evaluate(data, checkpoint, "val", args.output, args.batch)


def blind(args):
    checkpoint = args.weights
    val_metrics = checkpoint.parent / "val_metrics.json"
    settings = checkpoint.parent / "training_settings.json"
    if not checkpoint.is_file() or not val_metrics.is_file() or not settings.is_file():
        raise ValueError("Finish full training and validation before opening the held-out set.")
    if json.loads(settings.read_text(encoding="utf-8"))["smoke"]:
        raise ValueError("Blind evaluation requires the full-training checkpoint.")
    receipt = json.loads(val_metrics.read_text(encoding="utf-8"))
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != receipt["checkpoint_sha256"]:
        raise ValueError("The selected checkpoint changed after validation.")
    previous = args.output / "test_metrics.json"
    if previous.is_file():
        report = json.loads(previous.read_text(encoding="utf-8"))
        if report["checkpoint_sha256"] != receipt["checkpoint_sha256"]:
            raise ValueError("Blind evaluation was already completed with a different checkpoint.")
        print(previous.read_text(encoding="utf-8"))
        return

    data = args.bundle / "test.yaml"
    manifest = json.loads((args.bundle / "cushing-m3-test.json").read_text(encoding="utf-8"))
    chips = {chip["chip_id"] for chip in manifest["chips"] if chip["split"] == "test"}
    images = {path.stem for path in (args.bundle / "images/test").glob("*.tif")}
    labels = {path.stem for path in (args.bundle / "labels/test").glob("*.txt")}
    cfg = yaml.safe_load(data.read_text(encoding="utf-8"))
    if (manifest["use"] != "post_training_evaluation_only"
            or manifest["chip_count"] != len(manifest["chips"]) or len(chips) != 25
            or chips != images or chips != labels or cfg.get("test") != "images/test"
            or cfg.get("train") is not None or cfg.get("val") is not None
            or cfg["names"] != {int(key): value for key, value in manifest["classes"].items()}):
        raise ValueError("Expected exactly 25 evaluation-only test images with matching labels.")
    evaluate(data, checkpoint, "test", args.output, args.batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    training = subparsers.add_parser("train")
    training.add_argument("--model", choices=("yolo26s-seg.pt", "yolo26m-seg.pt"), default="yolo26s-seg.pt")
    training.add_argument("--epochs", type=int, default=120)
    training.add_argument("--smoke", action="store_true")
    testing = subparsers.add_parser("blind")
    testing.add_argument("--weights", required=True, type=Path)
    for command in (training, testing):
        command.add_argument("--bundle", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU accelerator.")
    args.output.mkdir(parents=True, exist_ok=True)
    (train if args.mode == "train" else blind)(args)


if __name__ == "__main__":
    main()
