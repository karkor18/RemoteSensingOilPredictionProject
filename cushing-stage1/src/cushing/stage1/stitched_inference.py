"""Run YOLO26-seg on overlapping 2023 RGB chips and stitch tank polygons."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import ColorInterp
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely.geometry import Polygon, shape
from shapely.strtree import STRtree

CRS = "EPSG:32614"
YEAR = 2023
ROOF_CLASSES = {0: "external_floating_roof", 1: "fixed_or_domed_roof"}
RGB = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
INFERENCE_MANIFEST = "cushing-m3-inference.json"
OUTPUT_NAME = "cushing_2023_yolo_detections.gpkg"
LAYER = "tank_detections"
FIELDS = {
    "detection_id": "str", "naip_year": "int64", "class_id": "int64", "roof_type": "str",
    "confidence": "float64", "area_m2": "float64", "chip_id": "str", "chip_ids": "str",
    "source_item_ids": "str", "support_chips": "int64", "edge_clearance_px": "int64",
}


@dataclass(frozen=True)
class Detection:
    geometry: Polygon
    class_id: int
    confidence: float
    chip_id: str
    edge_clearance_px: int
    source_item_ids: tuple[str, ...] = ()


def project_mask(mask, origin, valid, transform, edge_px):
    """Return the main metric polygon, chip clearance in pixels, and rejection reason."""
    mask = np.asarray(mask) > 0
    col, row = origin
    height, width = valid.shape
    if not (0 <= col <= width - mask.shape[1] and 0 <= row <= height - mask.shape[0]):
        raise ValueError("Prediction crop lies outside the source chip.")
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    if not len(ys):
        return None, 0, "empty_mask"
    top, bottom = row + ys[0], row + ys[-1] + 1
    left, right = col + xs[0], col + xs[-1] + 1
    clearance = int(min(top, left, height - bottom, width - right))
    if clearance < edge_px:
        return None, clearance, "chip_edge"
    tight = mask[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    if (tight & ~valid[top:bottom, left:right]).any():
        return None, clearance, "nodata"
    polygons = []
    for geom, _ in shapes(tight.astype("uint8"), mask=tight,
                          transform=transform @ Affine.translation(left, top)):
        polygon = shape(geom)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        polygons.extend(part for part in getattr(polygon, "geoms", (polygon,))
                        if part.geom_type == "Polygon" and part.area > 0)
    if not polygons:
        return None, clearance, "empty_mask"
    return max(polygons, key=lambda part: (part.area, part.bounds)), clearance, None


def spatial_nms(detections, threshold=0.5):
    """Keep confidence-ranked polygons using class-agnostic polygon IoU in UTM."""
    if not 0 < threshold <= 1:
        raise ValueError("Geospatial NMS IoU must be in (0, 1].")
    ordered = sorted(detections, key=lambda d: (
        -d.confidence, -d.edge_clearance_px, d.chip_id, d.geometry.bounds, d.class_id))
    geoms = [d.geometry for d in ordered]
    tree = STRtree(geoms)
    suppressed = set()
    kept = []
    for i, winner in enumerate(ordered):
        if i in suppressed:
            continue
        group = [winner]
        for j in sorted(tree.query(winner.geometry, predicate="intersects")):
            if j <= i or j in suppressed:
                continue
            intersection = winner.geometry.intersection(geoms[j]).area
            union = winner.geometry.area + geoms[j].area - intersection
            if intersection / union >= threshold:
                suppressed.add(j)
                group.append(ordered[j])
        kept.append((winner, group))
    return kept


def write_detections(output, groups):
    records, polygons = [], []
    for i, (winner, group) in enumerate(groups, start=1):
        chip_ids = sorted({d.chip_id for d in group})
        records.append(dict(
            detection_id=f"CUSH-YOLO-{i:06d}", naip_year=YEAR, class_id=winner.class_id,
            roof_type=ROOF_CLASSES[winner.class_id], confidence=winner.confidence,
            area_m2=winner.geometry.area, chip_id=winner.chip_id, chip_ids=json.dumps(chip_ids),
            source_item_ids=json.dumps(sorted({item for d in group for item in d.source_item_ids})),
            support_chips=len(chip_ids), edge_clearance_px=winner.edge_clearance_px,
        ))
        polygons.append(winner.geometry)
    attributes = pd.DataFrame.from_records(records, columns=list(FIELDS)).astype(FIELDS)
    frame = gpd.GeoDataFrame(attributes, geometry=polygons, crs=CRS)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stitched-", dir=output.parent) as work:
        temporary = Path(work) / output.name
        frame.to_file(temporary, layer=LAYER, driver="GPKG", engine="pyogrio",
                      geometry_type="Polygon", index=False)
        temporary.replace(output)


def predict_detections(model, manifest_path, confidence, edge_px, device):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chips = manifest["chips"]
    chip_ids = {chip["chip_id"] for chip in chips}
    if (manifest["year"] != YEAR or manifest["crs"] != CRS or not chips
            or len(chip_ids) != len(chips) or len(chips) != manifest["chip_count"]):
        raise ValueError("Expected the complete 2023 inference chip manifest in EPSG:32614.")
    if model.task != "segment" or model.names != ROOF_CLASSES:
        raise ValueError("Use the trained two-class Cushing YOLO26 segmentation checkpoint.")
    counts = Counter(chips=len(chips), empty_chips=0, predictions=0, chip_edge=0,
                     nodata=0, empty_mask=0)
    detections = []
    for chip in chips:
        chip_id = chip["chip_id"]
        relative = chip["rgb_path"]
        if relative != f"rgb/{chip_id}.tif" or Path(chip_id).name != chip_id:
            raise ValueError(f"Invalid RGB path for {chip_id}.")
        with rasterio.open(manifest_path.parent / relative) as src:
            transform = Affine(*chip["affine"])
            if (src.crs is None or src.crs.to_epsg() != 32614 or src.transform != transform
                    or (src.width, src.height) != (chip["width"], chip["height"])
                    or src.colorinterp != RGB or src.dtypes != ("uint8",) * 3
                    or src.tags().get("source_chip_sha256") != chip["source_chip_sha256"]):
                raise ValueError(f"RGB metadata does not match the manifest for {chip_id}.")
            valid = src.dataset_mask() > 0
            if not np.isclose(valid.mean(), chip["valid_fraction"], rtol=0, atol=1e-9):
                raise ValueError(f"RGB validity mask does not match the manifest for {chip_id}.")
            if not valid.any():
                counts["empty_chips"] += 1
                continue
            bgr = np.ascontiguousarray(src.read((3, 2, 1)).transpose(1, 2, 0))
        bgr[~valid] = 0
        result, = model.predict(bgr, imgsz=1024, retina_masks=True, conf=confidence,
                                device=device, save=False, verbose=False)
        if not len(result.boxes):
            continue
        if (result.masks is None or tuple(result.masks.shape[1:]) != valid.shape
                or len(result.masks) != len(result.boxes)):
            raise RuntimeError(f"Expected one native-resolution mask per detection in {chip_id}.")
        counts["predictions"] += len(result.boxes)
        for ((left, top, _, _), mask), cls, score in zip(
            result.masks.cpu().crops(), result.boxes.cls.cpu().tolist(),
            result.boxes.conf.cpu().tolist(), strict=True,
        ):
            polygon, clearance, reason = project_mask(mask, (left, top), valid, transform, edge_px)
            if reason:
                counts[reason] += 1
                continue
            detections.append(Detection(polygon, int(cls), float(score), chip_id, clearance,
                                        tuple(chip["source_item_ids"])))
    return detections, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(OUTPUT_NAME))
    parser.add_argument("--device", default="0")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--edge-px", type=int, default=2)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.confidence <= 1 or args.edge_px < 1 or not 0 < args.nms_iou <= 1:
        parser.error("Confidence and NMS IoU must be in (0, 1] and edge-px must be positive.")
    if not args.weights.is_file() or args.output.suffix.lower() != ".gpkg":
        parser.error("Use an existing checkpoint and a .gpkg output path.")
    from ultralytics import YOLO

    detections, counts = predict_detections(YOLO(str(args.weights)), args.manifest,
                                           args.confidence, args.edge_px, args.device)
    groups = spatial_nms(detections, args.nms_iou)
    write_detections(args.output, groups)
    print(json.dumps({
        **counts, "duplicates_suppressed": len(detections) - len(groups),
        "detections": len(groups), "crs": CRS, "layer": LAYER,
        "confidence": args.confidence, "edge_px": args.edge_px, "nms_iou": args.nms_iou,
        "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
