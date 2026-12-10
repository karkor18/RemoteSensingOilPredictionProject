"""Kaggle GPU worker for 2023 NAIP tank proposals and a QGIS review package."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlretrieve

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely.geometry import Polygon, shape
from shapely.strtree import STRtree

CRS = "EPSG:32614"
CHECKPOINT = "sam_vit_b_01ec64.pth"
WEIGHTS_URL = f"https://dl.fbaipublicfiles.com/segment_anything/{CHECKPOINT}"
SAM_SETTINGS = {"points_per_side": 48, "points_per_batch": 16,
                "pred_iou_thresh": 0.78, "stability_score_thresh": 0.87,
                "crop_n_layers": 0, "output_mode": "binary_mask"}
FILTERS = {"min_area_m2": 60, "max_area_m2": 14000, "min_circularity": 0.42,
           "max_aspect_ratio": 2.0, "iou_threshold": 0.55}
FIELDS = ("tank_id", "roof_type", "review_status", "source", "area_m2", "circularity",
          "naip_year", "source_item_ids", "chip_ids", "osm_ids", "edge_clipped",
          "sam_iou", "sam_stability", "reviewer", "review_date", "notes", "geometry")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def circularity(geom):
    return min(1.0, 4 * math.pi * geom.area / geom.length**2)


def proposals_on_chip(bundle, row, sam):
    path = bundle / row["rgb_path"]
    if sha256(path) != row["rgb_sha256"]:
        raise ValueError(f"{row['chip_id']}: RGB checksum differs from the bundle.")
    with rasterio.open(path) as src:
        if (src.dtypes != ("uint8",) * 3 or src.crs.to_string() != CRS
                or src.colorinterp != (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
                or src.transform != Affine(*row["affine"])
                or (src.width, src.height) != (row["width"], row["height"])):
            raise ValueError(f"{row['chip_id']}: unexpected RGB georeferencing or band metadata.")
        image = np.ascontiguousarray(np.moveaxis(src.read(), 0, -1))
        valid = src.dataset_mask() > 0
        transform = src.transform
    if not valid.any() or not math.isclose(float(valid.mean()), row["valid_fraction"], abs_tol=1e-9):
        raise ValueError(f"{row['chip_id']}: invalid chip mask.")
    image[~valid] = 0
    # Interiors at least one pixel from the chip border or the M1 AOI mask.
    safe = np.zeros_like(valid)
    safe[1:-1, 1:-1] = (valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1]
                         & valid[1:-1, :-2] & valid[1:-1, 2:])

    sam.generate(image)
    result = []
    pixel_area = abs(transform.determinant)
    for mask in sam.masks:
        if not FILTERS["min_area_m2"] <= mask["area"] * pixel_area <= 2 * FILTERS["max_area_m2"]:
            continue
        segment = mask["segmentation"]
        xmin, ymin, width, height = (int(value) for value in mask["bbox"])
        window = (slice(ymin, ymin + height + 1), slice(xmin, xmin + width + 1))
        segment = segment[window]
        clipped = segment & valid[window]
        if not clipped.any():
            continue
        local_transform = transform * Affine.translation(xmin, ymin)
        edge_clipped = bool(np.any(segment & ~safe[window]))
        for geometry, _ in shapes(clipped.astype("uint8"), mask=clipped, transform=local_transform):
            outer = shape(geometry)
            # Use the outer footprint and ignore mask holes caused by roof details.
            geom = Polygon(outer.exterior).simplify(0.3, preserve_topology=True)
            if not geom.is_valid or not FILTERS["min_area_m2"] <= geom.area <= FILTERS["max_area_m2"]:
                continue
            left, bottom, right, top = geom.bounds
            width, height = right - left, top - bottom
            compactness = circularity(geom)
            if (min(width, height) <= 0 or max(width, height) / min(width, height) > FILTERS["max_aspect_ratio"]
                    or compactness < FILTERS["min_circularity"]):
                continue
            result.append({"geometry": geom, "area_m2": geom.area, "circularity": compactness,
                           "edge_clipped": edge_clipped, "chip_id": row["chip_id"],
                           "source_item_ids": row["source_item_ids"],
                           "sam_iou": float(mask["predicted_iou"]),
                           "sam_stability": float(mask["stability_score"])})
    count = len(sam.masks)
    sam.masks = None
    return result, count


def is_duplicate(a, b):
    intersection = a.intersection(b).area
    if intersection <= 0:
        return False
    if intersection / (a.area + b.area - intersection) >= FILTERS["iou_threshold"]:
        return True
    smaller, larger = sorted((a, b), key=lambda geom: geom.area)
    radius = math.sqrt(larger.area / math.pi)
    return (intersection / smaller.area >= 0.78 and smaller.area / larger.area >= 0.45
            and smaller.centroid.distance(larger.centroid) <= 0.36 * radius)


def deduplicate(rows):
    # Intact and larger outer-shell outlines come first. Keep their original
    # geometry and accumulate provenance from the suppressed overlapping masks.
    ordered = sorted(rows, key=lambda r: (r["edge_clipped"], -r["area_m2"], -r["sam_iou"],
                                          r["chip_id"], r["geometry"].wkb))
    tree = STRtree([row["geometry"] for row in ordered])
    suppressed = set()
    for i, keep in enumerate(ordered):
        if i in suppressed:
            continue
        chip_ids = {keep["chip_id"]}
        source_ids = set(keep["source_item_ids"])
        for k in sorted(tree.query(keep["geometry"], predicate="intersects")):
            if k <= i or k in suppressed:
                continue
            other = ordered[k]
            if is_duplicate(keep["geometry"], other["geometry"]):
                suppressed.add(k)
                chip_ids.add(other["chip_id"])
                source_ids.update(other["source_item_ids"])
        yield keep, sorted(chip_ids), sorted(source_ids)


def review_rows(rows, tanks):
    entries, seen = [], set()
    for keep, chips, sources in deduplicate(rows):
        geom = keep["geometry"]
        matches = tanks.iloc[tanks.sindex.query(geom, predicate="intersects")]
        osm_ids = []
        for tank in matches.itertuples():
            overlap = geom.intersection(tank.geometry).area
            if overlap >= max(0.45 * tank.geometry.area, 0.25 * geom.area):
                osm_ids.append(tank.osm_id)
        seen.update(osm_ids)
        signature = hashlib.sha256(geom.normalize().wkb).hexdigest()[:16].upper()
        entries.append({**keep, "tank_id": f"CUSH-SAM-{signature}", "roof_type": None,
                        "review_status": "pending", "source": "samgeo_naip_2023", "naip_year": 2023,
                        "source_item_ids": json.dumps(sources), "chip_ids": json.dumps(chips),
                        "osm_ids": json.dumps(sorted(osm_ids)), "reviewer": None,
                        "review_date": None, "notes": None})
    return entries, seen


def write_review(folder, bundle, chips, rows):
    context = bundle / "labeling_context.gpkg"
    tanks = gpd.read_file(context, layer="mapped_tanks")
    footprints = gpd.read_file(context, layer="labeling_chips")
    if tanks.crs.to_string() != CRS or footprints.crs.to_string() != CRS:
        raise ValueError("The context layers must be in EPSG:32614.")
    footprints = footprints.loc[footprints.chip_id.isin({row["chip_id"] for row in chips})]
    if len(footprints) != len(chips):
        raise ValueError("The context layer is missing processed chip footprints.")
    entries, seen = review_rows(rows, tanks)
    proposals = gpd.GeoDataFrame(entries, columns=FIELDS, geometry="geometry", crs=CRS)
    proposals = proposals.astype({"area_m2": "float64", "circularity": "float64",
                                  "sam_iou": "float64", "sam_stability": "float64",
                                  "naip_year": "int32", "edge_clipped": "bool"})
    if not proposals.tank_id.is_unique or not proposals.is_valid.all():
        raise ValueError("The review output contains duplicate IDs or invalid geometries.")
    path = folder / "cushing_2023_samgeo_review.gpkg"
    temp = folder / ".cushing_2023_samgeo_review.partial.gpkg"
    temp.unlink(missing_ok=True)
    proposals.to_file(temp, layer="tank_proposals", index=False, engine="pyogrio", geometry_type="Polygon")
    footprints.to_file(temp, layer="labeling_chips", index=False, engine="pyogrio", geometry_type="Polygon")
    tanks.to_file(temp, layer="mapped_tanks", index=False, engine="pyogrio",
                  geometry_type="MultiPolygon", promote_to_multi=True)
    unmatched = tanks.loc[~tanks.osm_id.isin(seen)]
    unmatched.to_file(temp, layer="mapped_without_proposal", index=False,
                      engine="pyogrio", geometry_type="MultiPolygon", promote_to_multi=True)
    temp.replace(path)
    return {"proposals": len(proposals), "mapped_without_proposal": len(unmatched),
            "output_sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    # CUDA and SamGeo imports are confined to the GPU entry point.
    import torch
    import torchvision
    from samgeo import SamGeo

    manifest_path = args.bundle / "m2a-labeling-bundle.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["schema_version"], manifest["year"], manifest["gsd_m"], manifest["crs"]) != (1, 2023, 0.3, CRS):
        raise ValueError("Expected the Milestone 2A NAIP 2023 bundle in EPSG:32614.")
    if manifest["smoke_only"] and not args.smoke:
        raise ValueError("Attach the full bundle for a complete run.")
    chips = manifest["chips"]
    if not chips or len({row["chip_id"] for row in chips}) != len(chips):
        raise ValueError("The bundle has no chips or repeated IDs.")
    if args.smoke:
        chips = [max((row for row in chips if row["selection"] == "mapped_tank"),
                     key=lambda row: row["valid_fraction"])]
    args.output.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU accelerator before running the notebook.")
    seed = manifest["settings"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tensor = torch.arange(8, device="cuda", dtype=torch.float32)
    assert float((tensor @ tensor).cpu()) == 140.0
    checkpoint = args.cache / CHECKPOINT
    if not checkpoint.is_file():
        partial = checkpoint.with_suffix(".partial")
        urlretrieve(WEIGHTS_URL, partial)
        partial.replace(checkpoint)
    sam = SamGeo(model_type="vit_b", checkpoint=str(checkpoint), automatic=True,
                 device="cuda:0", sam_kwargs=SAM_SETTINGS)
    proposals, raw_masks = [], 0
    with torch.inference_mode():
        for idx, row in enumerate(chips, 1):
            results, count = proposals_on_chip(args.bundle, row, sam)
            proposals.extend(results)
            raw_masks += count
            if idx == len(chips) or idx % 25 == 0:
                print(f"Processed {idx}/{len(chips)} chips, {len(proposals)} retained masks", flush=True)
    if not raw_masks:
        raise RuntimeError("SAM returned no masks. Check the GPU profile and bundle.")
    result = write_review(args.output, args.bundle, chips, proposals)
    summary = {"smoke": args.smoke, "chips": len(chips),
               "chips_by_selection": dict(Counter(row["selection"] for row in chips)),
               "raw_masks": raw_masks, "retained_before_dedup": len(proposals), **result,
               "seed": seed, "sam_model": "vit_b", "sam_settings": SAM_SETTINGS, "filters": FILTERS,
               "checkpoint_url": WEIGHTS_URL, "checkpoint_sha256": sha256(checkpoint),
               "input_manifest_sha256": sha256(manifest_path), "worker_sha256": sha256(Path(__file__)),
               "segment_geospatial": version("segment-geospatial"), "torch": torch.__version__,
               "torchvision": torchvision.__version__, "torch_cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(0)}
    temp = args.output / ".run-summary.partial.json"
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.output / "run-summary.json")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
