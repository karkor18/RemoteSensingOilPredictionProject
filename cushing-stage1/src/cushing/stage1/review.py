"""Shared Milestone 2 review schema, triage, and final validation."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.optimize import linear_sum_assignment

CRS = "EPSG:32614"
REVIEW_LAYER = "reviewed_tanks"
CLASSES = ("external_floating_roof", "fixed_or_domed_roof", "under_construction_or_empty_pad")
STATUSES = ("pending", "accepted", "uncertain", "rejected")
MANUAL = "manual_naip_2023"
SAM = "samgeo_naip_2023"
REVIEW_FIELDS = ("tank_id", "roof_type", "review_status", "source", "naip_year",
                 "source_item_ids", "reviewer", "review_date", "area_m2", "circularity", "notes")


def require_frame(frame, fields):
    if frame.crs is None or frame.crs.to_epsg() != 32614:
        raise ValueError(f"Expected {CRS}.")
    missing = set(fields) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing fields: {', '.join(sorted(missing))}.")


def string_array(value):
    if pd.isna(value) or value == "":
        return []
    result = json.loads(value)
    if not isinstance(result, list) or not all(isinstance(x, str) and x.strip() for x in result):
        raise ValueError(f"Expected a JSON array of nonempty strings, got {value!r}.")
    return sorted(set(result))


def blank(values):
    return values.astype("string").fillna("").str.strip().eq("")


def valid_polygons(frame):
    return frame.geometry.geom_type.eq("Polygon") & frame.is_valid & ~frame.is_empty & (frame.area > 0)


def write_review(frame, source, output):
    if output.suffix.lower() != ".gpkg" or source.resolve() == output.resolve():
        raise ValueError("Choose a separate .gpkg output path.")
    if output.exists():
        raise FileExistsError(f"Output exists: {output}. Choose a new path to preserve existing edits.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".review-", dir=output.parent) as temp:
        staged = Path(temp) / output.name
        frame.to_file(staged, layer=REVIEW_LAYER, driver="GPKG", index=False)
        staged.rename(output)


def shell_rank(row, osm):
    geom = row.geometry
    coverage = geom.intersection(osm).area / osm.area
    relative_area = geom.area / osm.area
    # Prefer whole views with a complete shell, then round larger outlines.
    # Cap the area bonus to reduce preference for background enclosing a tank.
    return (row.edge_clipped == 0, coverage >= 0.95, geom.covers(osm.centroid),
            min(relative_area, 2.0) * row.circularity**2,
            coverage, row.circularity, row.sam_stability)


def triage(proposals, mapped, unmatched):
    require_frame(proposals, (*REVIEW_FIELDS, "osm_ids", "edge_clipped", "sam_stability"))
    for layer in (mapped, unmatched):
        require_frame(layer, ("osm_id",))
        if blank(layer.osm_id).any() or not layer.osm_id.is_unique:
            raise ValueError("Mapped OSM layers require unique nonempty osm_id values.")
    if (blank(proposals.tank_id).any() or not proposals.tank_id.is_unique
            or not valid_polygons(proposals).all()):
        raise ValueError("Raw proposals need unique IDs and valid single polygons.")
    if (mapped.geometry.isna().any() or not mapped.is_valid.all() or (mapped.area <= 0).any()
            or not set(unmatched.osm_id).issubset(mapped.osm_id)):
        raise ValueError("The mapped OSM inventory or unmatched layer is inconsistent.")
    rows = proposals.sort_values("tank_id").reset_index(drop=True).copy()
    osm_geoms = mapped.set_index("osm_id").geometry.to_dict()
    matches = [string_array(value) for value in rows.osm_ids]
    matched = sorted({osm_id for ids in matches for osm_id in ids})
    if set(matched) != set(osm_geoms) - set(unmatched.osm_id):
        raise ValueError("Raw OSM links disagree with mapped_tanks / mapped_without_proposal.")
    by_osm = {osm_id: [] for osm_id in matched}
    mapped_rows = []
    for idx, ids in enumerate(matches):
        if ids:
            mapped_rows.append(idx)
        for osm_id in ids:
            by_osm[osm_id].append(idx)
    row_columns = {idx: col for col, idx in enumerate(mapped_rows)}
    ranks = np.full((len(matched), len(mapped_rows)), np.inf)
    for j, osm_id in enumerate(matched):
        ordering = sorted(by_osm[osm_id],
                          key=lambda idx: shell_rank(rows.iloc[idx], osm_geoms[osm_id]), reverse=True)
        for position, idx in enumerate(ordering):
            ranks[j, row_columns[idx]] = position
    try:
        osm_indices, proposal_indices = linear_sum_assignment(ranks)
    except ValueError as exc:
        raise ValueError("Shared proposals prevent a unique retained row for each matched OSM ID.") from exc
    if len(osm_indices) != len(matched):
        raise ValueError("Could not retain one distinct proposal for each matched OSM ID.")
    retained = {matched[i]: mapped_rows[j] for i, j in zip(osm_indices, proposal_indices)}
    rows["triage_osm_id"] = pd.Series(dtype="string", index=rows.index)
    rows["triage_reason"] = "unmapped_clutter"
    rows["review_status"] = "rejected"
    keep_unmapped = (rows.edge_clipped.eq(0) & rows.area_m2.between(250, 12000)
                     & rows.circularity.ge(0.80) & rows.sam_stability.ge(0.90))
    keep_unmapped &= rows.index.map(lambda idx: not matches[idx])
    rows.loc[keep_unmapped, ["review_status", "triage_reason"]] = ["pending", "unmapped_candidate"]
    for osm_id, idx in retained.items():
        rows.loc[idx, ["review_status", "triage_reason", "triage_osm_id"]] = [
            "pending", "osm_shell_candidate", osm_id]
    for idx in mapped_rows:
        if rows.at[idx, "review_status"] == "rejected":
            rows.at[idx, "triage_reason"] = "osm_duplicate"
            targets = ", ".join(f"{osm_id} → {rows.at[retained[osm_id], 'tank_id']}" for osm_id in matches[idx])
            old = rows.at[idx, "notes"]
            prefix = f"{old} | " if pd.notna(old) and str(old).strip() else ""
            rows.at[idx, "notes"] = f"{prefix}Auto-rejected overlapping OSM proposal. Retained {targets}."
    summary = {"rows": len(rows), "mapped_total": len(mapped), "pending_osm": len(retained),
               "pending_unmapped": int(keep_unmapped.sum()),
               "rejected_osm_duplicates": int(rows.triage_reason.eq("osm_duplicate").sum()),
               "rejected_unmapped_clutter": int(rows.triage_reason.eq("unmapped_clutter").sum()),
               "mapped_without_proposal": len(unmatched), "matched_osm_lost": 0,
               "unmatched_osm_ids": sorted(unmatched.osm_id)}
    return rows, summary


def finalize(frame, footprints, reviewer, review_date):
    require_frame(frame, REVIEW_FIELDS)
    require_frame(footprints, ("year", "item_id"))
    if not reviewer.strip() or date.fromisoformat(review_date).isoformat() != review_date:
        raise ValueError("Provide a reviewer and a YYYY-MM-DD date.")
    rows = frame.copy()
    missing_id = blank(rows.tank_id)
    manual = rows.source.eq(MANUAL) | blank(rows.source)
    occupied = set(rows.tank_id.dropna())
    for idx in rows.index[missing_id & manual]:
        tank_id = "CUSH-M-" + str(uuid4())
        while tank_id in occupied:
            tank_id = "CUSH-M-" + str(uuid4())
        occupied.add(tank_id)
        rows.at[idx, "tank_id"] = tank_id
    rows.loc[manual, "source"] = MANUAL
    rows.loc[manual, "naip_year"] = 2023
    decided = rows.review_status.isin(("accepted", "uncertain", "rejected"))
    rows.loc[decided & blank(rows.reviewer), "reviewer"] = reviewer.strip()
    rows.loc[decided & blank(rows.review_date), "review_date"] = review_date
    valid = valid_polygons(rows)
    rows["area_m2"] = rows.area.where(valid)
    rows["circularity"] = (4 * np.pi * rows.area / rows.length**2).clip(upper=1).where(valid)
    footprints = footprints.loc[footprints.year.eq(2023), ["item_id", "geometry"]].reset_index(drop=True)
    if (footprints.empty or blank(footprints.item_id).any() or not footprints.is_valid.all()
            or (footprints.area <= 0).any()):
        raise ValueError("Expected valid 2023 NAIP source footprints.")
    raw_left, raw_right = footprints.sindex.query(rows.loc[valid].geometry, predicate="intersects")
    left = rows.index[valid].take(raw_left)
    overlap = shapely.area(shapely.intersection(rows.loc[left].geometry.array,
                                               footprints.geometry.iloc[raw_right].array)) > 0
    hits = pd.DataFrame({"row": left[overlap], "item": footprints.item_id.iloc[raw_right[overlap]].to_numpy()})
    item_ids = hits.groupby("row").item.agg(lambda values: json.dumps(sorted(set(values))))
    rows.loc[valid, "source_item_ids"] = rows.index[valid].map(item_ids).fillna("[]")
    return rows, validate_review(rows)


def validate_review(rows):
    require_frame(rows, REVIEW_FIELDS)
    accepted = rows.review_status.eq("accepted").fillna(False)
    active = accepted | rows.review_status.eq("uncertain").fillna(False)
    valid = valid_polygons(rows)
    valid_dates = rows.review_date.map(is_iso_date)
    ids = rows.tank_id.astype("string").str.strip()
    issues = {
        "pending": rows.review_status.eq("pending").fillna(False),
        "unknown_status": ~rows.review_status.isin(STATUSES),
        "missing_tank_id": blank(rows.tank_id),
        "invalid_active_geometry": active & (~valid | shapely.get_num_interior_rings(rows.geometry.array).astype(bool)),
        "duplicate_accepted_id": accepted & ids.where(accepted).duplicated(keep=False) & ~blank(ids),
        "accepted_missing_roof_type": accepted & blank(rows.roof_type),
        "accepted_invalid_roof_type": accepted & ~blank(rows.roof_type) & ~rows.roof_type.isin(CLASSES),
        "accepted_missing_provenance": accepted & (~rows.source.isin((SAM, MANUAL))
                                                    | ~rows.naip_year.isin([2023])
                                                    | ~rows.source_item_ids.map(has_source_items)),
        "accepted_missing_review_metadata": accepted & (blank(rows.reviewer) | ~valid_dates),
    }
    summary = {"rows": len(rows), "status_counts": {str(k): int(v) for k, v in
               rows.review_status.value_counts(dropna=False).items()}, "issues": {},
               "invalid_rejected_geometry": int((~valid & rows.review_status.eq("rejected")).sum())}
    for name, selected in issues.items():
        if selected.any():
            selected = selected.fillna(False)
            summary["issues"][name] = {"count": int(selected.sum()), "examples": [
                str(rows.at[idx, "tank_id"]) if not blank(rows.loc[[idx], "tank_id"]).iloc[0]
                else f"row {idx}" for idx in rows.index[selected][:8]]}
    summary["passed"] = not summary["issues"]
    return summary


def is_iso_date(value):
    try:
        return date.fromisoformat(value).isoformat() == value
    except (TypeError, ValueError):
        return False


def has_source_items(value):
    try:
        return bool(string_array(value))
    except (TypeError, ValueError):
        return False
