"""Interior shade on a horizontal floating roof, sampled on a north-up metric grid."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

FILL_FRACTIONS = tuple(np.linspace(0.0, 1.0, 21))
# Search the nominal registration first, then offsets in metres east/north.
JITTER_OFFSETS = tuple(sorted(product((0.0, -2.5, 2.5), repeat=2),
                              key=lambda xy: np.hypot(*xy)))


@dataclass(frozen=True)
class Cylinder:
    center_x: float
    center_y: float
    radius_m: float
    rim_height_m: float

    def __post_init__(self):
        if (not np.isfinite([self.center_x, self.center_y, self.radius_m, self.rim_height_m]).all()
                or min(self.radius_m, self.rim_height_m) <= 0):
            raise ValueError("A cylinder requires finite coordinates and positive radius and height.")


@dataclass(frozen=True)
class PixelGrid:
    """x0, y0 locate the upper-left *corner* of the supplied patch, in metres."""

    x0: float
    y0: float
    shape: tuple[int, int]
    pixel_size: float = 10.0

    def __post_init__(self):
        if (not np.isfinite([self.x0, self.y0, self.pixel_size]).all() or self.pixel_size <= 0
                or len(self.shape) != 2 or min(self.shape) <= 0
                or any(not isinstance(n, (int, np.integer)) for n in self.shape)):
            raise ValueError("Expected a finite grid origin, positive pixel size and patch shape.")


def simulate_shadow(tank: Cylinder, grid: PixelGrid, solar_azimuth_deg: float,
                    solar_elevation_deg: float, fill_fractions=FILL_FRACTIONS,
                    *, resolution_m: float = 0.5) -> np.ndarray:
    """Return [fill, row, col] shaded fractions of the whole pixel.

    Azimuth is clockwise from grid north. For each roof sample trace a ray
    towards the sun. The rim blocks it if it hits the wall below rim height.
    Samples outside the cylinder contribute zero. Pixel edges never move.
    """
    shadows, _ = _sample_cylinder(tank, grid, solar_azimuth_deg, solar_elevation_deg, fill_fractions, resolution_m)
    return shadows


def _sample_cylinder(tank, grid, solar_azimuth_deg, solar_elevation_deg, fill_fractions, resolution_m):
    fills = np.asarray(fill_fractions, dtype=float)
    if (fills.ndim != 1 or not fills.size or not np.isfinite(fills).all()
            or (fills < 0).any() or (fills > 1).any()):
        raise ValueError("Supply candidate fill fractions in [0, 1].")
    if not np.isfinite(solar_azimuth_deg) or not 0 < solar_elevation_deg <= 90:
        raise ValueError("Expected a finite azimuth and above-horizon solar elevation.")
    if not np.isfinite(resolution_m) or resolution_m <= 0:
        raise ValueError("Subpixel resolution must be finite and positive.")
    n = round(grid.pixel_size / resolution_m)
    if n < 1 or not np.isclose(n * resolution_m, grid.pixel_size, rtol=0, atol=1e-9):
        raise ValueError("Subpixel resolution must exactly divide the output pixel.")

    rows, cols = grid.shape
    x = grid.x0 - tank.center_x + (np.arange(cols * n) + 0.5) * resolution_m
    y = grid.y0 - tank.center_y - (np.arange(rows * n) + 0.5) * resolution_m
    radius_sq_left = tank.radius_m**2 - x[None, :]**2 - y[:, None]**2
    azimuth = np.deg2rad(solar_azimuth_deg)
    along = x[None, :] * np.sin(azimuth) + y[:, None] * np.cos(azimuth)
    to_wall = np.sqrt(np.maximum(0, along**2 + radius_sq_left)) - along
    roof = radius_sq_left >= 0
    to_wall[~roof] = np.inf
    horizontal_reach = (1 - fills) * tank.rim_height_m / np.tan(np.deg2rad(solar_elevation_deg))
    shadow = np.zeros((len(fills), rows, cols), dtype=float)
    for i, reach in enumerate(horizontal_reach):
        if reach > 0 and solar_elevation_deg < 90:
            shade = to_wall < reach
            shadow[i] = shade.reshape(rows, n, cols, n).mean(axis=(1, 3))
    return shadow, roof.reshape(rows, n, cols, n).mean(axis=(1, 3))


@dataclass(frozen=True)
class ShadowMatch:
    sim_fill_frac: float = np.nan
    sim_r2: float = np.nan
    sim_rmse: float = np.nan
    offset_x_m: float = np.nan
    offset_y_m: float = np.nan


def match_shadow(brightness, tank: Cylinder, grid: PixelGrid, solar_azimuth_deg: float,
                 solar_elevation_deg: float, fill_fractions=FILL_FRACTIONS, *,
                 jitter_offsets=JITTER_OFFSETS) -> ShadowMatch:
    """Profile out sunlit brightness and nonnegative shadow contrast per patch.

    All registrations use the same finite pixels centered on the nominal roof.
    In a mixed edge pixel the non-roof fraction has its own fitted brightness.
    These edge pixels help distinguish registration shift from shadow length.
    A spatially flat roof cannot distinguish full fill from absent contrast.
    """
    image = np.asarray(brightness, dtype=float)
    if image.shape != grid.shape:
        raise ValueError("Brightness patch shape must match its pixel grid.")
    offsets = np.asarray(jitter_offsets, dtype=float)
    if offsets.ndim != 2 or offsets.shape[1] != 2 or not len(offsets) or not np.isfinite(offsets).all():
        raise ValueError("Jitter offsets must be finite (east, north) pairs.")
    x = grid.x0 - tank.center_x + (np.arange(grid.shape[1]) + 0.5) * grid.pixel_size
    y = grid.y0 - tank.center_y - (np.arange(grid.shape[0]) + 0.5) * grid.pixel_size
    valid = np.isfinite(image) & (x**2 + y[:, None]**2 <= tank.radius_m**2)
    values = image[valid]
    if len(values) < 5 or np.ptp(values) <= 1e-12:
        return ShadowMatch()
    centered = values - values.mean()
    total_ss = centered @ centered
    fills = np.asarray(fill_fractions, dtype=float)
    best_ss = np.full(len(fills), np.inf)
    best_offsets = np.zeros((len(fills), 2))
    resolution_m = grid.pixel_size / np.ceil(grid.pixel_size / 0.5)
    for dx, dy in offsets:
        shifted = replace(tank, center_x=tank.center_x + dx, center_y=tank.center_y + dy)
        shadows, roof = _sample_cylinder(shifted, grid, solar_azimuth_deg, solar_elevation_deg, fills, resolution_m)
        templates = shadows[:, valid]
        templates -= templates.mean(axis=1, keepdims=True)
        # Mixed pixel model: I_sun - contrast*s + (I_pad-I_sun)*(1-roof).
        # Remove the common intercept and exterior term before fitting shade.
        outside = 1 - roof[valid]
        outside -= outside.mean()
        exterior_ss = outside @ outside
        target = centered
        if exterior_ss > 0:
            templates -= ((templates @ outside) / exterior_ss)[:, None] * outside
            target = centered - ((centered @ outside) / exterior_ss) * outside
        if target @ target <= 1e-12 * total_ss:
            return ShadowMatch()  # Edge mixing alone explains this patch.
        variation = (templates**2).sum(axis=1)
        # I = I_sun - contrast * s. A brighter 'shadow' is inadmissible.
        slope = np.divide(templates @ target, variation, out=np.zeros_like(variation), where=variation > 1e-12)
        errors = ((target - slope[:, None] * templates)**2).sum(axis=1)
        improved = (slope < 0) & (errors < best_ss)
        best_ss[improved] = errors[improved]
        best_offsets[improved] = (dx, dy)
    i = int(np.argmin(best_ss))
    if (not np.isfinite(best_ss[i]) or
            np.count_nonzero(np.isclose(best_ss, best_ss[i], rtol=0, atol=1e-12 * total_ss)) > 1):
        return ShadowMatch()
    return ShadowMatch(float(fills[i]), float(1 - best_ss[i] / total_ss),
                       float(np.sqrt(best_ss[i] / len(values))), *map(float, best_offsets[i]))
