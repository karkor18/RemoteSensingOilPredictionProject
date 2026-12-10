"""Package selected 2023 NAIP chips and their provenance for Kaggle labeling."""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import Affine
from shapely.geometry import LineString, Polygon

from .common import ROOT, config, now, resource_path, save_json, session, sha256

CRS = "EPSG:32614"
YEAR = 2023
RGB = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
STRATA = ("pond", "building", "bare_pad", "road")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_inventory():
    index = ROOT / "manifests/chips-2023.gpkg"
    gate = read_json(ROOT / "manifests/milestone1-gate.json")
    if not gate["automated_checks_pass"]:
        raise ValueError("The Milestone 1 automated integrity gate must pass.")
    chips = gpd.read_file(index, layer="chips").sort_values("chip_id").reset_index(drop=True)
    if chips.crs.to_string() != CRS or set(chips.year) != {YEAR} or not chips.chip_id.is_unique:
        raise ValueError("Expected unique 2023 chip IDs in the approved UTM 14N index.")
    stats = read_json(ROOT / "manifests/chips-2023-qa.json")
    if len(chips) != stats["chip_count"] or stats["resolution_m"] != 0.3:
        raise ValueError("The chip index and 0.3 m inventory disagree.")
    tanks = gpd.read_file(ROOT / "manifests/osm-tanks.geojson").to_crs(CRS)
    tanks = tanks.loc[tanks.osm_id.isin({row["osm_id"] for row in stats["candidate_checks"]}),
                      ["osm_id", "geometry"]].sort_values("osm_id")
    if len(tanks) != len(stats["candidate_checks"]) or not tanks.osm_id.is_unique:
        raise ValueError("The mapped candidates and Milestone 1 containment audit disagree.")
    return index, chips, tanks, stats


def select_context(chips, tanks, buffer_m, margin_m):
    positive = {}
    for tank in tanks.itertuples():
        direct = chips.sindex.query(tank.geometry, predicate="intersects")
        complete = chips.geometry.iloc[direct].covers(tank.geometry.buffer(margin_m))
        if not complete.any():
            raise ValueError(f"Missing complete chip for {tank.osm_id}.")
        for idx in chips.sindex.query(tank.geometry.buffer(buffer_m), predicate="intersects"):
            positive.setdefault(int(idx), "tank_buffer")
        for idx in direct:
            positive[int(idx)] = "mapped_tank"
    if any(chips.at[idx, "valid_fraction"] <= 0 for idx in positive):
        raise ValueError("A mapped or buffered candidate chip has no valid pixels.")
    return positive


def fetch_background(cache):
    if cache.is_file():
        return read_json(cache)
    cfg = config()
    west, south, east, north = cfg["aoi_bbox"]
    bbox = f"({south},{west},{north},{east})"
    filters = (
        'way["natural"="water"]', 'way["water"~"^(pond|reservoir|basin)$"]',
        'way["landuse"~"^(reservoir|basin)$"]',
        'way["building"]["building"!="no"]',
        'way["highway"~"^(primary|secondary|tertiary|residential|unclassified|service|track)$"]',
        'way["landuse"~"^(brownfield|construction|quarry)$"]',
        'way["surface"~"^(gravel|fine_gravel|compacted|dirt|ground)$"]["area"="yes"]',
    )
    query = "[out:json][timeout:45];(" + "".join(f"{f}{bbox};" for f in filters) + ");out geom;"
    errors = []
    for endpoint in cfg["overpass_urls"]:
        try:
            with session() as client:
                response = client.get(endpoint, params={"data": query}, timeout=60)
                response.raise_for_status()
                raw = response.json()
            if raw.get("remark") or not raw.get("elements"):
                raise ValueError(raw.get("remark", "Empty Overpass result"))
        except (ValueError, OSError) as error:
            errors.append(f"{endpoint}: {error}")
            continue
        raw["cushing_query"] = {"url": endpoint, "query": query, "retrieved_at": now()}
        save_json(cache, raw)
        return raw
    raise RuntimeError("Could not retrieve OSM background features. " + " | ".join(errors))


def background_features(raw):
    rows = []
    for element in raw["elements"]:
        tags = element.get("tags", {})
        coords = [(p["lon"], p["lat"]) for p in element.get("geometry", []) if p]
        if len(coords) < 2:
            continue
        if "natural" in tags or "water" in tags or tags.get("landuse") in {"reservoir", "basin"}:
            kind = "pond"
        elif "building" in tags:
            kind = "building"
        elif tags.get("area") == "yes" or tags.get("landuse") in {"brownfield", "construction", "quarry"}:
            kind = "bare_pad"
        else:
            kind = "road"
        if kind != "road" and (len(coords) < 4 or coords[0] != coords[-1]):
            continue
        geometry = LineString(coords) if kind == "road" else Polygon(coords)
        if geometry.is_valid and not geometry.is_empty:
            rows.append({"kind": kind, "evidence": f"osm/way/{element['id']}", "geometry": geometry})
    return gpd.GeoDataFrame(rows, columns=["kind", "evidence", "geometry"], crs=4326).to_crs(CRS)


def bare_surface_score(path):
    """Count 29 m patches with weak vegetation and exposed, bright soil tones."""
    with rasterio.open(path) as src:
        red, green, blue, nir = src.read(
            out_shape=(4, 64, 64), resampling=Resampling.average, out_dtype="float32")
        valid = src.dataset_mask(out_shape=(64, 64)) > 0
    ndvi = (nir - red) / np.maximum(nir + red, 1)
    exposed = valid & (ndvi >= -0.02) & (ndvi < 0.22) & (red > 95)
    exposed &= (red >= green - 3) & (green >= blue) & (red - blue >= 7)
    patches = exposed[:60, :60].reshape(10, 6, 10, 6).mean(axis=(1, 3))
    return int(np.count_nonzero(patches >= 0.65))


def select_background(chips, available, hints, quota, seed, bare_scores):
    pools = {kind: [] for kind in STRATA}
    thresholds = {"pond": 160, "building": 45, "bare_pad": 400, "road": 100}
    for idx in available:
        interior = chips.at[idx, "geometry"].buffer(-20, join_style="mitre")
        matches = hints.iloc[hints.sindex.query(interior, predicate="intersects")]
        best = {}
        for feature in matches.itertuples():
            overlap = feature.geometry.intersection(interior)
            strength = overlap.length if feature.kind == "road" else overlap.area
            if strength >= thresholds[feature.kind]:
                best[feature.kind] = max(best.get(feature.kind, (0, "")),
                                         (strength, feature.evidence))
        for kind, (strength, evidence) in best.items():
            pools[kind].append((idx, evidence, min(strength / thresholds[kind], 3)))
        if idx in bare_scores and bare_scores[idx] >= 1:
            pools["bare_pad"].append((idx, "naip_2023_exposed_surface_proxy",
                                      min(bare_scores[idx], 3)))

    rng = random.Random(seed)
    selected = {}
    for kind in STRATA:
        pool = pools[kind]
        rng.shuffle(pool)
        pool.sort(key=lambda row: row[2], reverse=True)
        count = 0
        for idx, evidence, _ in pool:
            geom = chips.at[idx, "geometry"]
            if any(geom.intersection(chips.at[other, "geometry"]).area > 0.15 * geom.area
                   for other in selected):
                continue
            selected[idx] = (kind, evidence)
            count += 1
            if count == quota:
                break
    return selected


def write_rgb(row, destination, excluded=None):
    source = ROOT / row.path
    source_hash = sha256(source)
    if source_hash != row.sha256:
        raise ValueError(f"{row.chip_id}: source hash differs from the repaired index.")
    with rasterio.open(source) as src:
        if (src.count != 4 or src.dtypes != ("uint8",) * 4
                or src.colorinterp != (*RGB, ColorInterp.undefined)
                or src.crs.to_string() != CRS or src.transform != Affine(*json.loads(row.affine))
                or not all(math.isclose(r, 0.3, abs_tol=1e-9) for r in src.res)
                or (src.width, src.height) != (row.width, row.height)):
            raise ValueError(f"{row.chip_id}: unexpected source chip metadata.")
        pixels, valid = src.read((1, 2, 3)), src.dataset_mask()
        if not math.isclose(float((valid > 0).mean()), row.valid_fraction, abs_tol=1e-9):
            raise ValueError(f"{row.chip_id}: valid mask differs from the index.")
        if excluded is not None:
            pixels[:, excluded] = 0
            valid[excluded] = 0
        profile = src.profile.copy()
        profile.update(count=3, nodata=None, photometric="RGB", num_threads=1)
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(destination, "w", **profile) as dst:
                dst.write(pixels)
                dst.write_mask(valid)
                dst.colorinterp = RGB
                dst.descriptions = ("Red", "Green", "Blue")
                dst.update_tags(naip_year=YEAR, source_chip_sha256=source_hash,
                                source_item_ids=row.source_item_ids)
    return pixels, valid


def package(output, index, chips, tanks, selected, settings, smoke=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".m2a-", dir=output.parent) as temp:
        folder = Path(temp)
        (folder / "rgb").mkdir()
        records = []
        for idx, (reason, evidence) in sorted(selected.items()):
            row = chips.loc[idx]
            relative = Path("rgb") / f"{row.chip_id}.tif"
            rgb_path = folder / relative
            pixels, valid = write_rgb(row, rgb_path)
            if smoke:
                with rasterio.open(rgb_path) as rgb:
                    assert rgb.colorinterp == RGB and rgb.dtypes == ("uint8",) * 3
                    assert rgb.crs.to_string() == CRS and rgb.nodata is None
                    assert rgb.transform == Affine(*json.loads(row.affine))
                    np.testing.assert_array_equal(rgb.read(), pixels)
                    np.testing.assert_array_equal(rgb.dataset_mask(), valid)
                assert sha256(ROOT / row.path) == row.sha256
            records.append({
                "chip_id": row.chip_id, "rgb_path": relative.as_posix(),
                "source_chip_path": row.path, "source_chip_sha256": row.sha256,
                "rgb_sha256": sha256(rgb_path), "affine": json.loads(row.affine),
                "width": int(row.width), "height": int(row.height),
                "source_item_ids": json.loads(row.source_item_ids),
                "valid_fraction": float(row.valid_fraction), "selection": reason, "evidence": evidence,
            })
        footprint = chips.loc[sorted(selected), ["chip_id", "geometry"]].copy()
        footprint["selection"] = [record["selection"] for record in records]
        footprint["evidence"] = [record["evidence"] for record in records]
        footprint["source_item_ids"] = [json.dumps(record["source_item_ids"]) for record in records]
        footprint.to_file(folder / "labeling_context.gpkg", layer="labeling_chips", index=False)
        tanks.to_file(folder / "labeling_context.gpkg", layer="mapped_tanks", index=False)
        for relative in ("requirements-gpu.txt", "requirements-gpu-labels.txt", "notebooks/samgeo_label.py"):
            shutil.copyfile(resource_path(relative), folder / Path(relative).name)
        summary = {"inventory_chips": len(chips), "mapped_candidates": len(tanks),
                   "tank_context_chips": settings["tank_context_chips"],
                   "bundled_chips": len(records), "selection_counts": dict(Counter(
                       record["selection"] for record in records))}
        save_json(folder / "m2a-labeling-bundle.json", {
            "schema_version": 1, "created_at": now(), "smoke_only": smoke, "year": YEAR,
            "audit_year": 2025, "gsd_m": 0.3, "crs": CRS, "summary": summary,
            "chip_index_sha256": sha256(index), "settings": settings,
            "sources": {"imagery": "USDA NAIP 2023",
                        "map_features": "© OpenStreetMap contributors, ODbL 1.0",
                        "osm_copyright_url": "https://www.openstreetmap.org/copyright"},
            "chips": records,
        })
        temporary = folder / "bundle.zip"
        with ZipFile(temporary, "w") as archive:
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path != temporary:
                    archive.write(path, path.relative_to(folder).as_posix())
        if smoke:
            with ZipFile(temporary) as archive:
                assert archive.testzip() is None and len(records) == 3
        temporary.replace(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buffer-m", type=float, default=150)
    parser.add_argument("--negatives-per-stratum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--context-json", type=Path, default=ROOT / "data/interim/osm/m2a-background.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/cushing-m2a-2023-kaggle.zip")
    parser.add_argument("--smoke-test", action="store_true", help="Verify three chips without a network request.")
    args = parser.parse_args()
    if not math.isfinite(args.buffer_m) or args.buffer_m < 0 or args.negatives_per_stratum < 1:
        parser.error("Use a finite, nonnegative buffer and at least one negative per stratum.")
    if args.output.suffix.lower() != ".zip":
        parser.error("The bundle output must be a .zip file.")

    index, chips, tanks, stats = load_inventory()
    positive = select_context(chips, tanks, args.buffer_m, stats["context_margin_m"])
    available = [i for i in chips.index if i not in positive and chips.at[i, "valid_fraction"] >= 0.95]
    selected = {idx: (reason, "osm_candidate_footprint") for idx, reason in positive.items()}
    settings = {"buffer_m": args.buffer_m, "negatives_per_stratum": args.negatives_per_stratum,
                "seed": args.seed, "minimum_background_valid_fraction": 0.95,
                "tank_context_chips": len(positive)}
    if args.smoke_test:
        direct = next(idx for idx, why in positive.items() if why == "mapped_tank")
        buffer = next((idx for idx, why in positive.items() if why == "tank_buffer" and
                       chips.at[idx, "valid_fraction"] < 1), None)
        if buffer is None:
            buffer = next(idx for idx, why in positive.items() if why == "tank_buffer")
        selected = {direct: selected[direct], buffer: selected[buffer],
                    available[0]: ("smoke_background", "test_only")}
        with TemporaryDirectory(prefix="m2a-smoke-") as temp:
            print(json.dumps(package(Path(temp) / "smoke.zip", index, chips, tanks,
                                     selected, settings, smoke=True)))
        return

    raw = fetch_background(args.context_json)
    hints = background_features(raw)
    nearby = [i for i in available if len(tanks.sindex.query(
        chips.at[i, "geometry"], predicate="dwithin", distance=args.buffer_m + 450))]
    rng = random.Random(args.seed)
    sample = rng.sample(nearby, min(len(nearby), max(72, args.negatives_per_stratum * 8)))
    scores = {idx: bare_surface_score(ROOT / chips.at[idx, "path"]) for idx in sample}
    background = select_background(chips, available, hints, args.negatives_per_stratum, args.seed, scores)
    counts = Counter(kind for kind, _ in background.values())
    if not all(counts[kind] for kind in STRATA):
        raise ValueError(f"Each background stratum needs at least one candidate. Found {dict(counts)}.")
    selected.update(background)
    settings.update(osm_context=raw.get("cushing_query"), osm_context_sha256=sha256(args.context_json),
                    osm_base_timestamp=raw.get("osm3s", {}).get("timestamp_osm_base"),
                    bare_surface_chips_sampled=len(sample),
                    background_shortfalls={kind: args.negatives_per_stratum - counts[kind]
                                           for kind in STRATA if counts[kind] < args.negatives_per_stratum})
    print(json.dumps(package(args.output, index, chips, tanks, selected, settings)))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
