"""Plan farm-aware splits and export reviewed 2023 YOLO segmentation labels."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import numpy as np
import yaml
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely import union_all
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from .common import ROOT, save_json, sha256
from .label_bundle import write_rgb
from .review import CLASSES, CRS, MANUAL, REVIEW_FIELDS, REVIEW_LAYER, require_frame, validate_review

SPLITS = ("train", "val", "test")
RATIOS = (0.72, 0.15, 0.13)
NEGATIVE_STRATA = ("pond", "building", "road", "bare_pad")
CHIP_FIELDS = ("chip_id", "year", "path", "sha256", "affine", "width", "height",
               "valid_fraction", "source_item_ids")


@dataclass(frozen=True)
class VisibleTank:
    tank_id: str
    roof_type: str
    geometry: Polygon
    visible_ratio: float


def check_review(rows, test=False):
    result = validate_review(rows)
    if not result["passed"]:
        raise ValueError("Finalize the review before exporting. " + json.dumps(result["issues"]))
    accepted = rows.loc[rows.review_status.eq("accepted")].reset_index(drop=True)
    if accepted.empty or (test and not accepted.source.eq(MANUAL).all()):
        raise ValueError("The test layer requires accepted, independently drawn manual labels."
                         if test else "The reviewed layer has no accepted tanks.")
    return accepted.sort_values("tank_id").reset_index(drop=True)


def overlaps(frame, geom):
    return [frame.iloc[i] for i in frame.sindex.query(geom, predicate="intersects")
            if geom.intersection(frame.geometry.iloc[i]).area > 0]


def polygon_parts(geom):
    if geom.geom_type == "Polygon":
        return [geom] if geom.area > 0 else []
    return [part for child in getattr(geom, "geoms", ()) for part in polygon_parts(child)]


def clipped_view(geom, found, min_visible_ratio, min_visible_area):
    labels, masks = [], {}
    for tank in found:
        cut = geom.intersection(tank.geometry)
        parts = sorted(polygon_parts(cut), key=lambda part: (-part.area, part.bounds))
        if not parts:
            continue
        ratio = min(1.0, parts[0].area / tank.geometry.area)
        if geom.covers(tank.geometry) or (ratio >= min_visible_ratio and parts[0].area >= min_visible_area):
            labels.append(VisibleTank(tank.tank_id, tank.roof_type, parts[0], ratio))
            parts = parts[1:]
        if parts:
            masks[tank.tank_id] = parts
    return labels, masks


def farm_components(tanks, distance):
    geoms = list(tanks.geometry)
    left, right = STRtree(geoms).query(geoms, predicate="dwithin", distance=distance)
    graph = coo_matrix((np.ones(len(left), dtype=bool), (left, right)), (len(geoms), len(geoms)))
    _, components = connected_components(graph, directed=False)
    return dict(zip(tanks.tank_id, map(int, components)))


def pixel_neighbors(entries):
    geoms = [entry["row"].geometry for entry in entries]
    neighbors = [set() for _ in entries]
    for i, j in STRtree(geoms).query(geoms, predicate="intersects").T:
        if i < j and geoms[i].intersection(geoms[j]).area > 0:
            neighbors[i].add(j)
            neighbors[j].add(i)
    return neighbors


def retain_positive(chips, tank_sets, groups, assignments, neighbors):
    compatible = {}
    for i, components in enumerate(groups):
        split = assignments[components[0]]
        if all(assignments[j] == split for j in components[1:]):
            compatible[i] = split
    views = Counter(tank_id for i in compatible for tank_id in tank_sets[i])
    ranked = sorted(compatible, key=lambda i: (
        -sum(1 / views[tank_id] for tank_id in tank_sets[i]),
        -len(tank_sets[i]), chips[i]["row"].chip_id))
    chosen, covered = {}, set()
    for add_redundant in (False, True):
        for i in ranked:
            if i in chosen or (not add_redundant and tank_sets[i] <= covered):
                continue
            split = compatible[i]
            if any(j in chosen and chosen[j] != split for j in neighbors[i]):
                continue
            chosen[i] = split
            covered.update(tank_sets[i])
    return chosen


def balance_loss(counts, totals):
    fractions = counts / np.maximum(totals, 1)
    target = np.asarray(RATIOS)[:, None]
    total_fraction = counts.sum(axis=-1) / max(totals.sum(), 1)
    loss = ((fractions - target * (totals > 0))**2).sum(axis=(-2, -1))
    loss += ((total_fraction - target[:, 0])**2).sum(axis=-1)
    loss += 10 * (counts.sum(axis=-1) == 0).sum(axis=-1)
    loss += 4 * ((counts[..., :2] == 0) & (totals[:2] > 0)).sum(axis=(-2, -1))
    # Encourage practical class counts in holdouts without requiring 30 examples
    # when the available inventory cannot support that in every split.
    minimum = np.minimum(30, np.floor(target[1:] * totals[:2]))
    shortfall = np.maximum(0, minimum - counts[..., 1:, :2])
    return loss + 0.15 * ((shortfall / np.maximum(minimum, 1))**2).sum(axis=(-2, -1))


def assign_farms(entries, components, seed):
    tank_classes = {tank.tank_id: CLASSES.index(tank.roof_type)
                    for entry in entries for tank in entry["tanks"]}
    farm_ids = sorted({components[tank_id] for tank_id in tank_classes})
    if len(farm_ids) < len(SPLITS):
        raise ValueError("Fewer than three farms have eligible positive chips. "
                         "Reduce --cluster-distance-m to look for more spatial gaps.")
    positions = {farm: i for i, farm in enumerate(farm_ids)}
    weights = np.zeros((len(farm_ids), len(CLASSES)), dtype=int)
    for tank_id, class_id in tank_classes.items():
        weights[positions[components[tank_id]], class_id] += 1
    tank_sets = [set(tank.tank_id for tank in entry["tanks"]) for entry in entries]
    groups = [sorted({positions[components[tank_id]] for tank_id in ids}) for ids in tank_sets]
    neighbors = pixel_neighbors(entries)
    # Chips spanning multiple farms and overlapping views favor assigning the
    # adjacent farms together. Evaluate actual retained coverage on the shortlist.
    affinity = Counter()
    for i, farm_positions in enumerate(groups):
        nearby = set(farm_positions)
        for j in neighbors[i]:
            nearby.update(groups[j])
        for a in farm_positions:
            affinity.update((a, b) for b in nearby if a < b)

    if len(farm_ids) <= 7:
        candidates = np.array(list(product(range(len(SPLITS)), repeat=len(farm_ids))), dtype=np.int8)
    else:
        rng = np.random.default_rng(seed)
        candidates = rng.choice(len(SPLITS), (4096, len(farm_ids)), p=RATIOS).astype(np.int8)
        candidates = np.unique(candidates, axis=0)
    totals = weights.sum(axis=0)
    counts = np.stack([(candidates == split) @ weights for split in range(len(SPLITS))], axis=1)
    scores = balance_loss(counts, totals)
    spatial_scores = scores.copy()
    if affinity:
        edges = np.array(list(affinity))
        conflict = candidates[:, edges[:, 0]] != candidates[:, edges[:, 1]]
        spatial_scores += (conflict @ np.asarray(list(affinity.values()))) / sum(affinity.values())
    shortlist = dict.fromkeys([*np.argsort(spatial_scores, kind="stable")[:48],
                               *np.argsort(scores, kind="stable")[:16]])

    best = None
    for i in shortlist:
        chosen = retain_positive(entries, tank_sets, groups, candidates[i], neighbors)
        covered = [set() for _ in SPLITS]
        for chip_index, split in chosen.items():
            covered[split].update(tank_sets[chip_index])
        actual = np.zeros_like(counts[0])
        for split, ids in enumerate(covered):
            for tank_id in ids:
                actual[split, tank_classes[tank_id]] += 1
        missing = 1 - actual.sum() / totals.sum()
        score = balance_loss(actual, totals) + 6 * missing
        if best is None or score < best[0]:
            best = score, candidates[i], chosen
    _, assignment, chosen = best
    retained = [{**entries[i], "split": SPLITS[split]} for i, split in sorted(chosen.items())]
    farm_splits = {farm: SPLITS[split] for farm, split in zip(farm_ids, assignment)}
    return retained, farm_splits


def select_negatives(positives, negatives, max_ratio, margin, dropped):
    by_split = {split: [e["row"].geometry for e in positives if e["split"] == split] for split in SPLITS}
    footprints = {split: union_all(geoms) for split, geoms in by_split.items() if geoms}
    remaining = {split: math.floor(len(geoms) * max_ratio / (1 - max_ratio))
                 for split, geoms in by_split.items()}
    slots = {}
    for entry in negatives:
        row = entry["row"]
        distances = sorted((row.geometry.distance(geom), split) for split, geom in footprints.items())
        if len(distances) > 1 and distances[1][0] <= distances[0][0] + margin:
            dropped[row.chip_id] = "background_split_buffer"
            continue
        dist, split = distances[0]
        slots.setdefault((split, entry["stratum"]), []).append((dist, entry))
    for pool in slots.values():
        pool.sort(key=lambda item: (-item[0], item[1]["row"].chip_id))
    kept = []
    for strata in (NEGATIVE_STRATA, ("other",)):
        while any(slots.get((split, stratum)) for split in SPLITS for stratum in strata):
            for split, stratum in product(SPLITS, strata):
                pool = slots.get((split, stratum))
                if not pool:
                    continue
                _, entry = pool.pop()
                row = entry["row"]
                if not remaining[split]:
                    dropped[row.chip_id] = "background_ratio"
                elif any(e["split"] != split and row.geometry.distance(e["row"].geometry) <= margin
                         for e in kept):
                    dropped[row.chip_id] = "background_split_buffer"
                else:
                    kept.append({**entry, "split": split})
                    remaining[split] -= 1
    return kept


def build_plan(rows, chips, review_ids, background_ids, cluster_distance=50, seed=2023, *,
               min_visible_ratio=0.25, min_visible_area=50, max_background_ratio=0.15, strata=None):
    tanks = check_review(rows)
    require_frame(chips, CHIP_FIELDS)
    if (not math.isfinite(cluster_distance) or cluster_distance < 0 or not chips.chip_id.is_unique
            or set(chips.year) != {2023} or not chips.is_valid.all()
            or not chips.geometry.geom_type.eq("Polygon").all() or chips.is_empty.any()):
        raise ValueError("Expected a unique and valid 2023 chip index and nonnegative cluster distance.")
    if (not 0 < min_visible_ratio <= 1 or not math.isfinite(min_visible_area)
            or min_visible_area <= 0 or not 0 <= max_background_ratio < 1):
        raise ValueError("Invalid visibility thresholds or background ratio.")
    if not (review_ids | background_ids).issubset(chips.chip_id):
        raise ValueError("The review context or verified background file contains unknown chip IDs.")
    uncertain = rows.loc[rows.review_status.eq("uncertain")].reset_index(drop=True)
    _, positive_candidates = chips.sindex.query(tanks.geometry, predicate="intersects")
    relevant = review_ids | background_ids | set(chips.chip_id.iloc[positive_candidates])
    candidates = chips.loc[chips.chip_id.isin(relevant)].sort_values("chip_id")
    positive, negative, dropped = [], [], {}
    strata = strata or {}
    for _, row in candidates.iterrows():
        if not 0 < row.valid_fraction <= 1:
            reason = "no_valid_pixels"
        elif overlaps(uncertain, row.geometry):
            reason = "uncertain_tank"
        else:
            found = overlaps(tanks, row.geometry)
            labels, masks = clipped_view(row.geometry, found, min_visible_ratio, min_visible_area)
            entry = {"row": row, "tanks": labels, "masks": masks}
            if labels:
                positive.append(entry)
                continue
            if found:
                reason = "only_border_slivers"
            elif row.chip_id not in background_ids:
                reason = "background_not_verified"
            else:
                stratum = strata.get(row.chip_id)
                negative.append({**entry, "stratum": stratum if stratum in NEGATIVE_STRATA else "other"})
                continue
        dropped[row.chip_id] = reason
    components = farm_components(tanks, cluster_distance)
    plan, farm_splits = assign_farms(positive, components, seed)
    retained = {entry["row"].chip_id for entry in plan}
    dropped.update({entry["row"].chip_id: "split_boundary" for entry in positive
                    if entry["row"].chip_id not in retained})
    plan.extend(select_negatives(plan, negative, max_background_ratio, cluster_distance, dropped))
    verify_leakage(plan)
    return plan, farm_splits, dropped, tanks.assign(farm_id=tanks.tank_id.map(components))


def verify_leakage(plan):
    chips = [entry["row"].geometry for entry in plan]
    tree = STRtree(chips)
    tank_splits = {}
    for idx, entry in enumerate(plan):
        split = entry["split"]
        for tank in entry["tanks"]:
            if tank_splits.setdefault(tank.tank_id, split) != split:
                raise ValueError(f"Tank ID leakage: {tank.tank_id}")
        for j in tree.query(chips[idx], predicate="intersects"):
            if j > idx and plan[j]["split"] != split and chips[idx].intersection(chips[j]).area > 0:
                raise ValueError(f"Pixel-footprint leakage: {entry['row'].chip_id} and {plan[j]['row'].chip_id}")


def yolo_line(geom, class_id, affine, width, height):
    if min(width, height) <= 0:
        raise ValueError("Invalid chip dimensions.")
    inv = ~affine
    original = [inv @ tuple(point[:2]) for point in geom.exterior.coords[:-1]]
    values = [(x / width, y / height) for x, y in original]
    if any(not math.isfinite(p) or p < -1e-8 or p > 1 + 1e-8 for xy in values for p in xy):
        raise ValueError("Polygon lies outside its chip.")
    encoded = [f"{min(1, max(0, p)):.9f}" for xy in values for p in xy]
    restored = [(float(x) * width, float(y) * height) for x, y in zip(encoded[::2], encoded[1::2])]
    if len(set(restored)) < 3 or not Polygon(restored).is_valid:
        raise ValueError("Polygon is invalid at export precision.")
    error = max(abs(a - b) for pair, other in zip(original, restored) for a, b in zip(pair, other))
    if error > 0.5:
        raise ValueError("Polygon failed the 0.5-pixel round-trip check.")
    return f"{class_id} " + " ".join(encoded), error


def attach_test_labels(plan, review, dropped, min_visible_ratio, min_visible_area):
    independent = check_review(review, test=True)
    uncertain = review.loc[review.review_status.eq("uncertain")].reset_index(drop=True)
    known = {tank.tank_id for entry in plan if entry["split"] == "test" for tank in entry["tanks"]}
    missing = known - set(independent.tank_id)
    if missing:
        raise ValueError("Reconcile missing test tank IDs after blind annotation: " + ", ".join(sorted(missing)))
    revised = []
    for entry in plan:
        if entry["split"] == "test":
            geom = entry["row"].geometry
            previous = {tank.tank_id: tank.geometry for tank in entry["tanks"]}
            found = overlaps(independent, geom)
            labels, masks = clipped_view(geom, found, min_visible_ratio, min_visible_area)
            by_id = {tank.tank_id: tank.geometry for tank in labels}
            if (overlaps(uncertain, geom)
                    or any(tank_id not in by_id or shape.intersection(by_id[tank_id]).area <= 0
                           for tank_id, shape in previous.items())):
                dropped[entry["row"].chip_id] = "test_label_conflict"
                continue
            if not labels and (found or entry["masks"]):
                dropped[entry["row"].chip_id] = "only_border_slivers"
                continue
            kept_masks = {tank_id: parts for tank_id, parts in entry["masks"].items() if tank_id not in by_id}
            entry = {**entry, "tanks": labels, "masks": {**kept_masks, **masks}}
        revised.append(entry)
    verify_leakage(revised)
    outside = set(independent.tank_id) - {tank.tank_id for entry in revised if entry["split"] == "test"
                                         for tank in entry["tanks"]}
    if outside:
        raise ValueError("Independent labels lack an eligible test view: " + ", ".join(sorted(outside)))
    return revised


def export_images(folder, plan, dropped, max_background_ratio):
    kept = []
    positives, backgrounds = Counter(), Counter()
    for entry in sorted(plan, key=lambda e: not e["tanks"]):
        row, split, tanks = entry["row"], entry["split"], entry["tanks"]
        if not tanks and backgrounds[split] >= math.floor(
                positives[split] * max_background_ratio / (1 - max_background_ratio)):
            dropped[row.chip_id] = "background_ratio_after_pixel_qa"
            continue
        affine = Affine(*json.loads(row.affine))
        full_chip = Polygon([affine @ pixel for pixel in
                            ((0, 0), (row.width, 0), (row.width, row.height), (0, row.height))])
        if full_chip.hausdorff_distance(row.geometry) > 1e-6:
            raise ValueError(f"{row.chip_id}: chip geometry and affine disagree.")
        if Path(row.chip_id).name != row.chip_id or row.chip_id in (".", ".."):
            raise ValueError(f"Invalid chip ID: {row.chip_id!r}.")
        image = folder / "images" / split / (row.chip_id + ".tif")
        shape = (row.height, row.width)
        inside = geometry_mask([tank.geometry for tank in tanks], shape, affine,
                               invert=True, all_touched=True) if tanks else None
        slivers = [geom for parts in entry["masks"].values() for geom in parts]
        excluded = geometry_mask(slivers, shape, affine, invert=True, all_touched=True) if slivers else None
        if inside is not None and excluded is not None and (inside & excluded).any():
            dropped[row.chip_id] = "border_mask_overlaps_label"
            continue
        image.parent.mkdir(parents=True, exist_ok=True)
        _, valid = write_rgb(row, image, excluded=excluded)
        if inside is not None and (not inside.any() or not valid[inside].all()):
            dropped[row.chip_id] = "tank_over_invalid_pixels"
            image.unlink()
            continue
        (positives if tanks else backgrounds)[split] += 1
        kept.append((entry, image, affine, int(excluded.sum()) if excluded is not None else 0))
    return kept


def active_classes(plan, keep_empty=False):
    used = {tank.roof_type for entry in plan for tank in entry["tanks"]}
    return {name: i for i, name in enumerate(name for name in CLASSES if keep_empty or name in used)}


def write_labels(folder, images, class_ids):
    records = []
    for entry, image, affine, masked_pixels in images:
        row, split, tanks = entry["row"], entry["split"], entry["tanks"]
        label = folder / "labels" / split / (row.chip_id + ".txt")
        label.parent.mkdir(parents=True, exist_ok=True)
        lines = [yolo_line(tank.geometry, class_ids[tank.roof_type], affine, row.width, row.height)
                 for tank in sorted(tanks, key=lambda item: item.tank_id)]
        label.write_text("".join(line + "\n" for line, _ in lines), encoding="ascii")
        records.append({"chip_id": row.chip_id, "split": split, "source_rgb_nir_sha256": row.sha256,
                        "image_sha256": sha256(image), "label_sha256": sha256(label),
                        "source_path": row.path, "affine": json.loads(row.affine),
                        "width": int(row.width), "height": int(row.height),
                        "source_item_ids": json.loads(row.source_item_ids),
                        "tank_ids": sorted(tank.tank_id for tank in tanks),
                        "visible_area_ratios": {tank.tank_id: tank.visible_ratio for tank in tanks},
                        "masked_tank_ids": sorted(entry["masks"]), "masked_pixels": masked_pixels,
                        "background_stratum": entry.get("stratum") if not tanks else None,
                        "max_roundtrip_px": max((error for _, error in lines), default=0.0)})
    return records


def split_summary(plan):
    counts = {}
    for split in SPLITS:
        entries = [entry for entry in plan if entry["split"] == split]
        unique = {tank.tank_id: tank.roof_type for entry in entries for tank in entry["tanks"]}
        classes = Counter(unique.values())
        background = Counter(entry["stratum"] for entry in entries if not entry["tanks"])
        counts[split] = {"chips": len(entries), "unique_tanks": len(unique),
                         "background_chips": sum(background.values()), "background_strata": dict(background),
                         "clipped_labels": sum(tank.visible_ratio < 1
                                               for entry in entries for tank in entry["tanks"]),
                         "chips_with_border_masks": sum(bool(entry["masks"]) for entry in entries),
                         "classes": {name: classes[name] for name in CLASSES}}
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path, help="Finalized reviewed_tanks GeoPackage")
    parser.add_argument("--review-context", required=True, type=Path, help="Raw Kaggle GeoPackage")
    parser.add_argument("--output", required=True, type=Path, help="Fresh output directory")
    parser.add_argument("--chip-index", type=Path, default=ROOT / "manifests/chips-2023.gpkg")
    parser.add_argument("--verified-background", type=Path, help="Text file with one QGIS-confirmed negative chip ID per line")
    parser.add_argument("--include-reviewed-negatives", action="store_true",
                        help="Use tank-free labeling chips from an AOI confirmed reviewed in QGIS")
    parser.add_argument("--max-background-ratio", type=float, default=0.15,
                        help="Maximum background fraction of the chips in each split")
    parser.add_argument("--test-labels", type=Path, help="Separately finalized blind test annotations")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--cluster-distance-m", type=float, default=50,
                        help="Connect tanks separated by at most this gap in metres")
    parser.add_argument("--min-visible-ratio", type=float, default=0.25)
    parser.add_argument("--min-visible-area-m2", type=float, default=50)
    parser.add_argument("--keep-empty-classes", action="store_true",
                        help="Keep the full source class mapping even for classes with no exported labels")
    parser.add_argument("--seed", type=int, default=2023)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory.")
    if args.plan_only and args.test_labels:
        parser.error("Use independent test labels only for export.")
    rows = gpd.read_file(args.labels, layer=REVIEW_LAYER)
    chips = gpd.read_file(args.chip_index, layer="chips")
    context = gpd.read_file(args.review_context, layer="labeling_chips")
    background = (set(args.verified_background.read_text(encoding="utf-8-sig").split())
                  if args.verified_background else set())
    review_ids = set(context.chip_id)
    if args.include_reviewed_negatives:
        background.update(review_ids)
    strata = dict(zip(context.chip_id, context.selection)) if "selection" in context else {}
    plan, assignment, dropped, tanks = build_plan(rows, chips, review_ids, background,
                                                  args.cluster_distance_m, args.seed,
                                                  min_visible_ratio=args.min_visible_ratio,
                                                  min_visible_area=args.min_visible_area_m2,
                                                  max_background_ratio=args.max_background_ratio, strata=strata)
    planned = split_summary(plan)
    planned_chips = {entry["row"].chip_id: entry["split"] for entry in plan}
    if not args.plan_only and any(planned[split]["unique_tanks"] == 0 for split in SPLITS):
        parser.error(f"A split has no eligible tanks. Adjust the cluster distance or seed. {planned}")
    if args.test_labels:
        plan = attach_test_labels(plan, gpd.read_file(args.test_labels, layer=REVIEW_LAYER), dropped,
                                  args.min_visible_ratio, args.min_visible_area_m2)
    test_plan = [entry for entry in plan if entry["split"] == "test"]
    export_plan = plan if args.test_labels else [entry for entry in plan if entry["split"] != "test"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dataset-", dir=args.output.parent) as work:
        folder = Path(work) / "dataset"
        folder.mkdir()
        test_chips = [{"chip_id": entry["row"].chip_id, "geometry": entry["row"].geometry}
                      for entry in test_plan]
        if test_chips and not args.test_labels:
            test_package = folder / "test_review.gpkg"
            gpd.GeoDataFrame(test_chips, crs=CRS).to_file(test_package, layer="test_chips", index=False)
            rows.loc[:, [*REVIEW_FIELDS, "geometry"]].iloc[:0].to_file(
                test_package, layer=REVIEW_LAYER, index=False, engine="pyogrio", geometry_type="Polygon")
        images = [] if args.plan_only else export_images(folder, export_plan, dropped, args.max_background_ratio)
        actual = [entry for entry, *_ in images]
        class_ids = active_classes(plan if args.plan_only else actual, args.keep_empty_classes)
        records = write_labels(folder, images, class_ids)
        included = {record["chip_id"] for record in records}
        exported = split_summary(actual)
        if not args.plan_only:
            export_splits = SPLITS if args.test_labels else SPLITS[:2]
            if any(exported[split]["unique_tanks"] == 0 for split in export_splits):
                parser.error(f"A split has no exportable tanks after pixel QA. {exported}")
            data = {split: f"images/{split}" for split in export_splits}
            data["names"] = {class_id: name for name, class_id in class_ids.items()}
            (folder / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        covered = {tank.tank_id for entry in plan if args.plan_only or entry["row"].chip_id in included
                   or (entry["split"] == "test" and not args.test_labels) for tank in entry["tanks"]}
        uncovered = sorted(set(tanks.tank_id) - covered)
        coverage = 1 - len(uncovered) / len(tanks)
        coverage_columns = planned if args.plan_only else exported
        checked_splits = SPLITS if (args.plan_only or args.test_labels) else SPLITS[:2]
        warnings = {split: [name for name in CLASSES[:2] if not coverage_columns[split]["classes"][name]]
                    for split in checked_splits}
        farms = [{"farm_id": int(farm_id), "split": assignment.get(farm_id),
                  "tank_ids": sorted(group.tank_id)}
                 for farm_id, group in tanks.groupby("farm_id")]
        manifest = {
            "year": 2023, "crs": CRS, "seed": args.seed,
            "cluster_distance_m": args.cluster_distance_m, "min_visible_ratio": args.min_visible_ratio,
            "min_visible_area_m2": args.min_visible_area_m2, "max_background_ratio": args.max_background_ratio,
            "include_reviewed_negatives": args.include_reviewed_negatives,
            "target_ratios": dict(zip(SPLITS, RATIOS)),
            "classes": {class_id: name for name, class_id in class_ids.items()},
            "inputs_sha256": {name: sha256(path) for name, path in vars(args).items()
                              if name in ("labels", "chip_index", "review_context", "test_labels",
                                          "verified_background") and path},
            "farms": farms,
            "planned": planned, "exported": exported,
            "test_reserved": not bool(args.test_labels),
            "missing_common_classes": warnings,
            "test_common_classes_below_30": [name for name in CLASSES[:2]
                                             if coverage_columns["test"]["classes"][name] < 30]
            if "test" in checked_splits else [],
            "planned_chips": planned_chips, "accepted_tanks": len(tanks), "coverage_ratio": coverage,
            "covered_tanks": len(covered & set(tanks.tank_id)),
            "leakage_checks": {"shared_tank_ids": 0, "overlapping_chip_footprints": 0},
            "uncovered_accepted_tank_ids": uncovered,
            "dropped_chips": dropped, "exported_chips": records,
        }
        save_json(folder / "split-manifest.json", manifest)
        folder.rename(args.output)
    print(json.dumps({"planned": planned, "exported": exported,
                      "dropped_chips": dict(Counter(dropped.values())),
                      "accepted_tanks": len(tanks), "covered_tanks": manifest["covered_tanks"],
                      "coverage_ratio": coverage,
                      "uncovered_tanks": len(uncovered), "farm_clusters": len(farms),
                      "missing_common_classes": warnings, "leakage_checks": manifest["leakage_checks"],
                      "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
