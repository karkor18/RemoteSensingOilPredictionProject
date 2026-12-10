"""Robust radial fits of tank outlines in UTM zone 14N (EPSG:32614)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from pyproj import Transformer
from scipy.optimize import least_squares
from shapely.geometry import MultiPolygon, Point, Polygon

METRIC_CRS = "EPSG:32614"
TO_LON_LAT = Transformer.from_crs(METRIC_CRS, "EPSG:4326", always_xy=True)


@dataclass(frozen=True)
class CircleFit:
    center_x: float | None = None
    center_y: float | None = None
    center_lon: float | None = None
    center_lat: float | None = None
    radius_m: float | None = None
    circularity: float | None = None
    fit_rmse_m: float | None = None
    fit_iou: float | None = None
    geometry: Polygon | None = None
    qa_flags: tuple[str, ...] = ()


def fit_circle(geometry: Polygon | MultiPolygon | None, *, source_pixel_m: float = 0.3) -> CircleFit:
    """Fit a mathematical circle to uniform samples of a polygon's exterior."""
    if (not isinstance(geometry, (Polygon, MultiPolygon)) or geometry.is_empty
            or not geometry.is_valid or geometry.area <= 0):
        return CircleFit(qa_flags=("invalid_footprint",))

    flags = []
    outline = geometry
    if isinstance(geometry, MultiPolygon):
        outline = max(geometry.geoms, key=lambda part: part.area)
        flags.append("multipart_footprint")
    circularity = 4 * np.pi * geometry.area / geometry.length**2
    if circularity < 0.85:
        flags.append("low_circularity")

    ring = outline.exterior
    count = int(np.clip(np.ceil(ring.length / 0.5), 128, 2048))
    samples = shapely.get_coordinates(shapely.line_interpolate_point(
        ring, np.linspace(0, ring.length, count, endpoint=False)))
    origin = samples.mean(axis=0)
    local = samples - origin
    algebraic, _, rank, _ = np.linalg.lstsq(
        np.column_stack((2 * local, np.ones(count))), (local**2).sum(axis=1), rcond=None)
    if rank < 3:
        return CircleFit(circularity=circularity, qa_flags=(*flags, "circle_fit_failed"))
    initial_center = algebraic[:2]

    def residual(parameters):
        return np.linalg.norm(local - parameters[:2], axis=1) - parameters[2]

    initial_radius = np.median(np.linalg.norm(local - initial_center, axis=1))
    fit = least_squares(residual, [*initial_center, initial_radius], loss="huber",
                        f_scale=0.5, bounds=([-np.inf, -np.inf, 0], np.inf))
    if not fit.success or not np.isfinite(fit.x).all() or fit.x[2] <= 0:
        return CircleFit(circularity=circularity, qa_flags=(*flags, "circle_fit_failed"))

    x, y = map(float, origin + fit.x[:2])
    radius = float(fit.x[2])
    rmse = float(np.sqrt(np.mean(fit.fun**2)))
    # Simple Features stores linear rings. Use a 256-sided representation of the fit.
    circle = Point(x, y).buffer(radius, quad_segs=64)
    intersection = circle.intersection(geometry).area
    iou = intersection / (circle.area + geometry.area - intersection)
    if rmse > max(1.0, 2 * source_pixel_m):
        flags.append("high_fit_rmse")
    if iou < 0.90:
        flags.append("low_fit_iou")
    lon, lat = TO_LON_LAT.transform(x, y)
    return CircleFit(x, y, lon, lat, radius, circularity, rmse, iou, circle, tuple(flags))
