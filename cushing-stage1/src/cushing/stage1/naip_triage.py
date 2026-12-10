"""Conservative geometric and RGB+NIR refinement of pending 2023 proposals."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd
import shapely
from rasterio.enums import ColorInterp
from rasterio.errors import WindowError
from rasterio.features import geometry_mask, geometry_window
from shapely.geometry import Point

from .review import require_frame, string_array

REFIT = "auto_shadow_circle_refit"
RECTANGULAR = "auto_triage_rectangular"
VEGETATION = "auto_triage_vegetation"
WATER = "auto_triage_water"
BANDS = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.undefined)


def shape_metrics(geom):
    radius = shapely.minimum_bounding_radius(geom)
    rect = geom.minimum_rotated_rectangle
    return geom.area / (math.pi * radius**2), geom.area / rect.area, rect


def fit_circle(geom, osm, rectangle):
    """Fit original boundary vertices with reproducible RANSAC and a local refit."""
    vertices = np.asarray(geom.normalize().exterior.coords, dtype=float)[:-1, :2]
    if len(vertices) < 12:
        return None
    if len(vertices) > 512:
        vertices = vertices[np.linspace(0, len(vertices), 512, endpoint=False, dtype=int)]
    osm_center = np.asarray(osm.centroid.coords[0])[:2]
    points = vertices - osm_center
    sides = np.diff(np.asarray(rectangle.exterior.coords)[:, :2], axis=0)
    minor_radius = np.linalg.norm(sides, axis=1).min() / 2
    osm_radius = math.sqrt(osm.area / math.pi)
    minimum = max(0.88 * minor_radius, 0.93 * osm_radius)
    maximum = min(1.12 * minor_radius, 1.45 * osm_radius)
    max_shift = max(1.2, 0.20 * osm_radius)
    if minimum > maximum:
        return None

    rng = np.random.default_rng(2023)
    samples = np.array([rng.choice(len(points), 3, replace=False) for _ in range(512)])
    a, b, c = points[samples].transpose(1, 0, 2)
    u, v = b - a, c - a
    div = 2 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    good = np.abs(div) > 0.1
    a, u, v, div = a[good], u[good], v[good], div[good]
    u2, v2 = (u**2).sum(axis=1), (v**2).sum(axis=1)
    centers = a + np.column_stack((u2 * v[:, 1] - v2 * u[:, 1],
                                   u[:, 0] * v2 - v[:, 0] * u2)) / div[:, None]
    radii = np.linalg.norm(centers - a, axis=1)
    plausible = (radii >= minimum) & (radii <= maximum) & (np.linalg.norm(centers, axis=1) <= max_shift)
    if not plausible.any():
        return None
    centers, radii = centers[plausible], radii[plausible]
    residuals = np.abs(np.linalg.norm(points - centers[:, None, :], axis=2) - radii[:, None])
    inliers = residuals <= np.clip(0.025 * radii, 0.60, 1.35)[:, None]
    counts = inliers.sum(axis=1)
    errors = np.divide((residuals * inliers).sum(axis=1), np.maximum(counts, 1))
    fits = np.lexsort((errors, -counts))
    for i in fits:
        if counts[i] < math.ceil(0.60 * len(points)):
            return None
        rim = points[inliers[i]]
        fit, _, rank, _ = np.linalg.lstsq(np.column_stack((2 * rim, np.ones(len(rim)))),
                                          (rim**2).sum(axis=1), rcond=None)
        center = fit[:2]
        r2 = fit[2] + center @ center
        if rank < 3 or not minimum**2 <= r2 <= maximum**2 or np.linalg.norm(center) > max_shift:
            continue
        radius = math.sqrt(r2)
        shifted = points - center
        close = abs(np.linalg.norm(shifted, axis=1) - radius) <= np.clip(0.025 * radius, 0.60, 1.35)
        angles = np.arctan2(shifted[close, 1], shifted[close, 0])
        sectors = np.floor((angles + math.pi) * (6 / math.pi)).astype(int) % 12
        if close.mean() >= 0.60 and len(np.unique(sectors)) >= 7:
            return Point(center + osm_center).buffer(radius, quad_segs=16), float(close.mean())
    return None


def sample_window(raster, original, candidate=None):
    """Read a small native-resolution window and mask each region by its pixel centers."""
    geometries = {"interior": original}
    if candidate is not None:
        rim_width = max(0.9, min(1.8, 0.12 * math.sqrt(candidate.area / math.pi)))
        geometries = {"interior": candidate, "rim": candidate.difference(candidate.buffer(-rim_width)),
                      "trim": original.difference(candidate)}
    try:
        window = geometry_window(raster, list(geometries.values()), boundless=True)
    except WindowError:
        return None
    if (window.col_off < 0 or window.row_off < 0 or window.col_off + window.width > raster.width
            or window.row_off + window.height > raster.height
            or max(window.width, window.height) > 1024):
        return None
    data = raster.read(window=window, out_dtype="float32")
    valid = raster.read_masks(window=window).all(axis=0)
    transform = raster.window_transform(window)
    samples = {}
    for name, geom in geometries.items():
        inside = geometry_mask([geom], valid.shape, transform, invert=True)
        usable = inside & valid
        count = usable.sum()
        if count < 32 or count < 0.95 * inside.sum():
            return None
        samples[name] = data[:, usable]
    return samples


def luminance(data):
    r, g, b, _ = data
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def shadow_evidence(samples):
    inside, rim, trim = (samples[key] for key in ("interior", "rim", "trim"))
    roof_light, rim_light = (float(np.quantile(luminance(data), 0.65)) for data in (inside, rim))
    trim_light = luminance(trim)
    dark = ((trim_light <= min(90, 0.70 * rim_light, 0.78 * roof_light))
            & (trim.mean(axis=0) <= 0.80 * np.quantile(rim.mean(axis=0), 0.65)))
    dark_fraction = float(dark.mean())
    bright_fraction = float((trim_light >= max(85, 0.82 * rim_light)).mean())
    if min(roof_light, rim_light) < 90 or dark_fraction < 0.72 or bright_fraction > 0.18:
        return None
    return dark_fraction


def index(a, b):
    denominator = a + b
    return np.divide(a - b, denominator, out=np.zeros_like(denominator), where=denominator > 0)


def spectral_screen(data):
    red, green, blue, nir = data
    ndvi, ndwi = index(nir, red), index(green, nir)
    median_ndvi, median_ndwi = float(np.median(ndvi)), float(np.median(ndwi))
    light = luminance(data)
    if median_ndvi >= 0.45 and (ndvi >= 0.35).mean() >= 0.65:
        reason = VEGETATION
    elif (median_ndwi >= 0.18 and ((ndwi >= 0.12) & (nir <= 65) & (light <= 110)).mean() >= 0.65
          or median_ndwi >= 0.05 and ((light >= 8) & (light <= 51) & (nir <= 38)
                                       & (nir <= green) & (blue >= 0.8 * green)).mean() >= 0.70):
        reason = WATER
    else:
        reason = None
    return reason, median_ndvi, median_ndwi


def add_note(rows, idx, note):
    previous = rows.at[idx, "notes"]
    rows.at[idx, "notes"] = f"{previous} | {note}" if pd.notna(previous) and previous else note


def refine_pending(rows, mapped, raster):
    """Refine a fresh triage result. Preserve every row and all roof assignments."""
    require_frame(rows, ("review_status", "roof_type", "osm_ids", "triage_osm_id", "triage_reason",
                         "area_m2", "circularity", "edge_clipped", "notes"))
    require_frame(mapped, ("osm_id",))
    if (raster.crs is None or raster.crs.to_epsg() != 32614 or raster.dtypes != ("uint8",) * 4
            or raster.colorinterp != BANDS or not np.allclose(raster.res, (0.3, 0.3))
            or raster.transform.b != 0 or raster.transform.d != 0):
        raise ValueError("Expected the native 0.3 m 2023 RGB+NIR mosaic in EPSG:32614.")
    rows = rows.copy()
    for column in ("mec_ratio", "rectangularity", "median_ndvi", "median_ndwi"):
        rows[column] = np.nan
    osm_geoms = mapped.set_index("osm_id").geometry.to_dict()
    counts = Counter()
    for row in rows.loc[rows.review_status.eq("pending")].itertuples():
        idx, geom = row.Index, row.geometry
        mec, rectangularity, rect = shape_metrics(geom)
        rows.loc[idx, ["mec_ratio", "rectangularity"]] = [mec, rectangularity]
        if string_array(row.osm_ids):
            if row.circularity >= 0.88 and mec >= 0.86:
                continue
            counts["osm_refit_candidates"] += 1
            if row.edge_clipped != 0:
                counts["osm_edge_clipped"] += 1
                continue
            osm = osm_geoms[row.triage_osm_id]
            fit = fit_circle(geom, osm, rect)
            if fit is None:
                counts["osm_circle_fit_failed"] += 1
                continue
            circle, inlier_fraction = fit
            circularity = 4 * math.pi * circle.area / circle.length**2
            if (circle.intersection(osm).area < 0.94 * osm.area
                    or geom.difference(circle).area < 0.025 * geom.area
                    or circle.difference(geom).area > 0.04 * circle.area
                    or circularity < 0.95):
                counts["osm_geometry_guard_failed"] += 1
                continue
            samples = sample_window(raster, geom, circle)
            if samples is None:
                counts["osm_insufficient_valid_naip"] += 1
                continue
            dark_fraction = shadow_evidence(samples)
            if dark_fraction is None:
                counts["osm_shadow_guard_failed"] += 1
                continue
            rows.at[idx, "geometry"] = circle
            rows.loc[idx, ["area_m2", "circularity", "triage_reason"]] = [circle.area, circularity, REFIT]
            rows.loc[idx, ["mec_ratio", "rectangularity"]] = shape_metrics(circle)[:2]
            add_note(rows, idx, f"{REFIT}: {geom.area:.1f} to {circle.area:.1f} m²; "
                     f"rim inliers {inlier_fraction:.0%}; dark trimmed pixels {dark_fraction:.0%}.")
            counts[REFIT] += 1
            continue

        samples = sample_window(raster, geom)
        reason = None
        if samples is None:
            counts["unmapped_insufficient_valid_naip"] += 1
        else:
            reason, ndvi, ndwi = spectral_screen(samples["interior"])
            rows.loc[idx, ["median_ndvi", "median_ndwi"]] = [ndvi, ndwi]
        if mec < 0.80 or rectangularity > 0.88:
            reason = RECTANGULAR
        if reason:
            rows.loc[idx, ["review_status", "triage_reason"]] = ["rejected", reason]
            if reason == RECTANGULAR:
                note = f"MEC ratio {mec:.3f}; rectangularity {rectangularity:.3f}."
            else:
                note = f"Median NDVI {ndvi:.3f}; median NDWI {ndwi:.3f}."
            add_note(rows, idx, f"{reason}: {note}")
            counts[reason] += 1
    pending = rows.review_status.eq("pending")
    mapped_pending = pending & rows.triage_osm_id.notna()
    summary = {"osm_refit_candidates": counts.pop("osm_refit_candidates", 0),
               "osm_circle_refit": counts.pop(REFIT, 0),
               "unmapped_rejected_shape": counts.pop(RECTANGULAR, 0),
               "unmapped_rejected_ndvi": counts.pop(VEGETATION, 0),
               "unmapped_rejected_ndwi": counts.pop(WATER, 0),
               "guard_counts": dict(sorted(counts.items())),
               "pending_osm": int(mapped_pending.sum()), "pending_unmapped": int((pending & ~mapped_pending).sum())}
    return rows, summary
