"""Plot fitted roof shadows alongside real clear Sentinel-2 brightness patches."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

from .features import (CLEAR_FRACTION, S2_COLUMNS, S2_OBSERVATIONS, S2_PATCH_FILE, TIME, _observations,
                       _read_sensor, patch_image_grid, prepare_tanks, read_patches, shadow_geometry)
from .progress import ROOT, progress, write_bytes
from .registry import DEFAULT_REGISTRY, load_registry
from .shadow_sim import Cylinder, PixelGrid, ShadowMatch, match_shadow, simulate_shadow

DEMO_FIGURE = "reports/figures/s2_shadow_simulator_demo.png"
MIN_RADIUS_M = 35.0
MATCH_BUDGET = 180
EXAMPLES = 3


@dataclass(frozen=True)
class Example:
    tank_id: str
    date_utc: str
    sun_azimuth: float
    sun_elevation: float
    grid_azimuth: float
    tank: Cylinder
    grid: PixelGrid
    image: np.ndarray
    fit: ShadowMatch


def _condition_distance(a: Example, b: Example) -> float:
    azimuth_diff = (a.sun_azimuth - b.sun_azimuth + 180) % 360 - 180
    return np.linalg.norm([a.fit.sim_fill_frac - b.fit.sim_fill_frac,
                           (a.sun_elevation - b.sun_elevation) / 90, azimuth_diff / 180])


def select_examples(observations: pd.DataFrame, tanks: pd.DataFrame, patches: pd.DataFrame) -> list[Example]:
    obs = _observations(observations, tanks, S2_COLUMNS)
    eligible = (obs.valid_pixel_frac.between(CLEAR_FRACTION, 1) & np.isfinite(obs.brightness_mean)
                & obs.solar_elevation_deg.between(0, 90, inclusive="right") & np.isfinite(obs.solar_azimuth_deg))
    candidates = obs.loc[eligible].merge(patches.drop(columns="date_utc", errors="ignore"),
                                        on=["item_id", "tank_id"], validate="one_to_one").join(tanks, on="tank_id")
    candidates = candidates.loc[candidates.radius_m.ge(MIN_RADIUS_M)]
    if "pixel_size" in candidates:
        candidates = candidates.loc[candidates.pixel_size.eq(10)]
    # Spread a reproducible sample across roofs and acquisitions before preferring good fits.
    candidates = candidates.sort_values(["tank_id", TIME, "item_id"]).sample(frac=1, random_state=0)
    candidates = candidates.iloc[candidates.groupby("tank_id").cumcount().to_numpy().argsort(kind="stable")]
    fitted = []
    fitted_tanks = set()
    with progress("Fitting diagnostic candidates", total=min(len(candidates), MATCH_BUDGET), unit="patch",
                  mininterval=0.2) as bar:
        for attempt, row in enumerate(candidates.itertuples(), start=1):
            if attempt == MATCH_BUDGET + 1:
                bar.total = len(candidates)
            image, grid = patch_image_grid(row)
            tank, grid_azimuth = shadow_geometry(row)
            fit = match_shadow(image, tank, grid, grid_azimuth, row.solar_elevation_deg)
            if np.isfinite(fit.sim_fill_frac):
                date_utc = getattr(row, TIME).date().isoformat()
                fitted.append(Example(row.tank_id, date_utc, row.solar_azimuth_deg, row.solar_elevation_deg,
                                      grid_azimuth, tank, grid, image, fit))
                fitted_tanks.add(row.tank_id)
            bar.update()
            if attempt >= MATCH_BUDGET and len(fitted_tanks) >= EXAMPLES:
                bar.total = attempt
                break
    if len(fitted_tanks) < EXAMPLES:
        raise ValueError("Need three distinct fitted, clear floating roofs of at least 35 m radius.")

    examples = [max(fitted, key=lambda example: example.fit.sim_r2)]
    while len(examples) < EXAMPLES:
        pool = [candidate for candidate in fitted if all(candidate.tank_id != chosen.tank_id for chosen in examples)]
        examples.append(max(pool, key=lambda candidate: candidate.fit.sim_r2 + min(
            _condition_distance(candidate, chosen) for chosen in examples)))
    return sorted(examples, key=lambda example: example.fit.sim_fill_frac)


def render_shadow_demo(examples: list[Example], output: Path) -> None:
    columns = ("Simulated shadow · 0.5 m", "Simulated template · 10 m", "Sentinel-2 brightness · 10 m")
    fig, axes = plt.subplots(EXAMPLES, len(columns), figsize=(10.5, 11.5), layout="constrained")
    fig.suptitle("Floating-roof shadows over Cushing", fontsize=17, weight="bold")
    for ax, title in zip(axes[0], columns, strict=True):
        ax.set_title(title, fontsize=11, pad=34)
    with BytesIO() as buffer, progress("Rendering shadow diagnostic", total=EXAMPLES, unit="tank") as bar:
        try:
            for panels, example in zip(axes, examples, strict=True):
                grid, tank, fit = example.grid, example.tank, example.fit
                fitted_tank = replace(tank, center_x=tank.center_x + fit.offset_x_m,
                                      center_y=tank.center_y + fit.offset_y_m)
                n = round(grid.pixel_size / 0.5)
                fine_grid = PixelGrid(grid.x0, grid.y0, (grid.shape[0] * n, grid.shape[1] * n), 0.5)
                args = (example.grid_azimuth, example.sun_elevation, [fit.sim_fill_frac])
                fine = simulate_shadow(fitted_tank, fine_grid, *args)[0]
                coarse = simulate_shadow(fitted_tank, grid, *args)[0]
                width, height = grid.shape[1] * grid.pixel_size, grid.shape[0] * grid.pixel_size
                extent = (0, width, -height, 0)
                center = (fitted_tank.center_x - grid.x0, fitted_tank.center_y - grid.y0)
                panels[1].text(0.5, 1.02, f"{example.tank_id}  ·  {example.date_utc} UTC  ·  "
                               f"Sun {example.sun_elevation:.1f}° elev / {example.sun_azimuth:.1f}° az\n"
                               f"sim_fill_frac {fit.sim_fill_frac:.2f}  ·  sim_r2 {fit.sim_r2:.3f}",
                               transform=panels[1].transAxes, ha="center", va="bottom", fontsize=9)
                lo, hi = np.nanpercentile(example.image, [2, 98])
                for ax, image, cmap, bounds in zip(
                    panels, (fine, coarse, example.image), ("Greys", "Greys", "gray"), ((0, 1), (0, 1), (lo, hi)),
                    strict=True,
                ):
                    colors = plt.get_cmap(cmap).with_extremes(bad="#ced8dd")
                    ax.imshow(image, cmap=colors, vmin=bounds[0], vmax=bounds[1], extent=extent,
                              interpolation="nearest", origin="upper")
                    ax.add_patch(Circle(center, tank.radius_m, fill=False, edgecolor="#18788d", linewidth=0.75))
                    ax.set_axis_off()
                bar.update()
            fig.supxlabel("Blue outlines show the fitted rim. Blue-gray pixels are masked in Sentinel-2.",
                          fontsize=9)
            fig.savefig(buffer, format="png", dpi=300, facecolor="white")
            write_bytes(output, buffer.getvalue())
        finally:
            plt.close(fig)


def main(argv=None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--s2-patch-file", type=Path)
    args = parser.parse_args(argv)
    try:
        tanks = prepare_tanks(load_registry(args.registry_path))
        observations = _read_sensor(root / S2_OBSERVATIONS, S2_COLUMNS)
        patches = read_patches(args.s2_patch_file or root / S2_PATCH_FILE,
                               tank_ids=tanks.index[tanks.radius_m.ge(MIN_RADIUS_M)].tolist())
        examples = select_examples(observations, tanks, patches)
        output = root / DEMO_FIGURE
        render_shadow_demo(examples, output)
    except (KeyError, OSError, ValueError) as error:
        print(f"Shadow diagnostic failed: {error}", file=sys.stderr)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
