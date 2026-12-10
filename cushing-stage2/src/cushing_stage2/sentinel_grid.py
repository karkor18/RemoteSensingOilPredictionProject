"""A shared metric AOI grid and pixel-center masks for both Sentinel sensors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import Affine, from_origin

from .progress import progress
from .registry import FLOATING_ROOF, load_registry

EPSG = 32614
RESOLUTION_M = 10
BUFFER_M = 200
EXPECTED_TANKS = 353
TO_WGS84 = Transformer.from_crs(EPSG, 4326, always_xy=True)


@dataclass(frozen=True)
class Grid:
    bounds: tuple[float, float, float, float]
    shape: tuple[int, int]
    transform: Affine
    centroid_lonlat: tuple[float, float]

    @property
    def bbox_wgs84(self) -> tuple[float, float, float, float]:
        return TO_WGS84.transform_bounds(*self.bounds)

    def pixel_centers(self) -> tuple[np.ndarray, np.ndarray]:
        height, width = self.shape
        return (self.bounds[0] + RESOLUTION_M * (np.arange(width) + 0.5),
                self.bounds[3] - RESOLUTION_M * (np.arange(height) + 0.5))


@dataclass(frozen=True)
class TankZones:
    tank_id: str
    interior: np.ndarray
    exterior: np.ndarray
    rim: np.ndarray


def build_grid(tanks: gpd.GeoDataFrame) -> Grid:
    west, south, east, north = tanks.total_bounds
    centroid = TO_WGS84.transform((west + east) / 2, (south + north) / 2)
    step = RESOLUTION_M
    left, bottom = np.floor((np.array([west, south]) - BUFFER_M) / step) * step
    right, top = np.ceil((np.array([east, north]) + BUFFER_M) / step) * step
    shape = (int((top - bottom) / step), int((right - left) / step))
    return Grid((left, bottom, right, top), shape, from_origin(left, top, step, step), centroid)


def load_cushing(path: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, Grid]:
    registry = load_registry(path, floating_only=False).to_crs(epsg=EPSG)
    tanks = registry.loc[registry["roof_type"].eq(FLOATING_ROOF)].sort_values("tank_id")
    if len(tanks) != EXPECTED_TANKS:
        raise ValueError(f"Expected {EXPECTED_TANKS} Cushing floating-roof tanks, found {len(tanks)}.")
    if registry.geometry.is_empty.any() or registry.geometry.isna().any():
        raise ValueError("The Stage 1 registry contains empty or missing tank footprints.")
    return tanks, registry, build_grid(tanks)


def pixel_distances(x_pixels, y_pixels, x, y, radius, limit):
    """Return local flat pixel indices and distances in units of tank radius."""
    cols = np.flatnonzero(np.abs(x_pixels - x) <= limit * radius)
    rows = np.flatnonzero(np.abs(y_pixels - y) <= limit * radius)
    indexes = rows[:, None] * len(x_pixels) + cols[None, :]
    distance = np.hypot(x_pixels[cols][None, :] - x, y_pixels[rows][:, None] - y) / radius
    return indexes, distance


def tank_zones(tanks: gpd.GeoDataFrame, neighbors: gpd.GeoDataFrame, grid: Grid) -> list[TankZones]:
    centers = tanks.geometry.centroid
    x_center = tanks["center_x"] if "center_x" in tanks else centers.x
    y_center = tanks["center_y"] if "center_y" in tanks else centers.y
    radii = tanks["radius_m"].to_numpy(dtype=float)
    if not np.isfinite([x_center, y_center, radii]).all() or (radii <= 0).any():
        raise ValueError("Tank centers and positive radii must be finite.")

    footprints = rasterize(
        neighbors.geometry, out_shape=grid.shape, transform=grid.transform, dtype="uint8",
    ).ravel().astype(bool)
    x_pixels, y_pixels = grid.pixel_centers()
    zones = []
    with progress("Preparing tank pixel masks", total=len(tanks), unit="tank") as bar:
        for tank_id, x, y, radius in zip(tanks["tank_id"], x_center, y_center, radii, strict=True):
            indexes, distance = pixel_distances(x_pixels, y_pixels, x, y, radius, 1.8)
            exterior = (distance >= 1.2) & (distance <= 1.8) & ~footprints[indexes]
            zones.append(TankZones(
                str(tank_id), indexes[distance <= 0.9], indexes[exterior],
                indexes[(distance >= 0.8) & (distance <= 1.15)],
            ))
            bar.update()
    return zones
