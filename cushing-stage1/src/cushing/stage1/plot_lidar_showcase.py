"""Render one Cushing floating-roof tank from the local M4 EPT cache."""
from __future__ import annotations

import argparse
import json
from math import floor
from pathlib import Path
from time import perf_counter

import numpy as np
from pyproj import network
from scipy.optimize import least_squares

from .circle_fit import CircleFit, METRIC_CRS
from .common import ROOT, sha256
from .lidar_height import DEFAULT_CACHE, FLOATING, GROUND_OFFSET_M, TILE_SIZE_M, EptSource, tank_bounds

DEFAULT_OUTPUT = ROOT.parent / "assets/figures/lidar_3d_tank_showcase.png"
DEFAULT_QA = ROOT / "data/final/cushing_tanks_3d_qa.json"
SEARCH_M = 2.5  # M4 widened annulus half-width
MAX_CANDIDATES = 3


def _bounds(row):
    return tank_bounds(CircleFit(center_x=row["center_x"], center_y=row["center_y"],
                                 radius_m=row["radius_m"]))


def _cached_window(source, row, records):
    # M4 can cache individual tank windows or their enclosing 400 m tile group.
    window = _bounds(row)
    _, path = source._query(window)
    if path.is_file():
        return window, path
    tile_x = floor(row["center_x"] / TILE_SIZE_M)
    tile_y = floor(row["center_y"] / TILE_SIZE_M)
    group = [_bounds(tank) for tank in records if tank["radius_m"] is not None
             and floor(tank["center_x"] / TILE_SIZE_M) == tile_x
             and floor(tank["center_y"] / TILE_SIZE_M) == tile_y]
    west, south, east, north = zip(*group)
    _, path = source._query((min(west), min(south), max(east), max(north)))
    return window, path


def _points(source, path, window, row):
    # This decoder only opens a local .npz. No PDAL query or fallback is used.
    points = source._load_cache(path)
    if points is None:
        return None
    west, south, east, north = window
    x, y, z = (points[field] for field in ("X", "Y", "Z"))
    classes = points["Classification"]
    usable = ((west <= x) & (x <= east) & (south <= y) & (y <= north)
              & np.isfinite(z) & ~np.isin(classes, [7, 18]))
    if "Withheld" in points.dtype.names:
        usable &= points["Withheld"] == 0
    else:
        usable &= (points["ClassFlags"] & 4) == 0
    return x[usable] - row["center_x"], y[usable] - row["center_y"], z[usable], classes[usable]


def _rim_offset(x, y, z, classes, row):
    """Fit a diagnostic center shift to high rim returns at the NAIP radius."""
    radius = row["radius_m"]
    rim = ((classes != 2) & (np.abs(np.hypot(x, y) - radius) <= SEARCH_M)
           & (np.abs(z - row["rim_elev_m"]) <= 0.65))
    east, north = x[rim], y[rim]
    sectors = np.floor((np.arctan2(north, east) % (2 * np.pi)) * 12 / (2 * np.pi))
    if len(east) < 30 or np.unique(sectors).size < 8:
        return None

    def residual(offset):
        return np.hypot(east - offset[0], north - offset[1]) - radius

    offset = least_squares(residual, [0, 0], loss="soft_l1", f_scale=0.35).x
    before = float(np.median(np.abs(residual([0, 0]))))
    after = float(np.median(np.abs(residual(offset))))
    if not 1.5 <= np.linalg.norm(offset) <= 2.6 or after >= before:
        return None
    return offset, int(rim.sum()), before, after


def _select_tank(records, source):
    candidates = [row for row in records if row["roof_type"] == FLOATING
                  and 14 <= (row["rim_height_m"] or 0) <= 15 and row["radius_m"] >= 35
                  and row["interior_roof_elev_m"] is not None
                  and row["rim_elev_m"] - row["interior_roof_elev_m"] >= 5
                  and row["ground_pts"] >= 300 and row["interior_pts"] >= 500
                  and row["rim_pts"] >= 30 and row["ground_sectors"] >= 8]
    candidates.sort(key=lambda row: (abs(row["rim_height_m"] - 14.6), -row["rim_pts"], row["tank_id"]))
    attempted = 0
    for row in candidates:
        window, path = _cached_window(source, row, records)
        if not path.is_file():
            continue
        attempted += 1
        points = _points(source, path, window, row)
        if points is not None:
            fit = _rim_offset(*points, row)
            if fit is not None:
                return row, points, fit, path
        if attempted == MAX_CANDIDATES:
            break
    raise ValueError("No well-supported 1.5–2.6 m rim offset in the three ranked local tank windows.")


def _render(output, row, points, offset):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Circle
    from matplotlib.ticker import MultipleLocator

    ink, muted, teal, orange = "#142539", "#4e6275", "#007e79", "#ff9950"
    x, y, z, classes = points
    radius, ground, rim = (row[key] for key in ("radius_m", "ground_elev_m", "rim_height_m"))
    deck = row["interior_roof_elev_m"] - ground
    height = z - ground
    distance = np.hypot(x - offset[0], y - offset[1])
    original_distance = np.hypot(x, y)
    pad = ((classes == 2) & (original_distance >= radius + GROUND_OFFSET_M[0])
           & (original_distance <= radius + GROUND_OFFSET_M[1]))
    visible = (original_distance <= radius + GROUND_OFFSET_M[1])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
                         "axes.labelcolor": ink, "axes.edgecolor": "#c6d0da",
                         "xtick.color": muted, "ytick.color": muted})
    fig, (plan, profile) = plt.subplots(1, 2, figsize=(13, 6.35),
                                       gridspec_kw={"width_ratios": [1, 1.04]})
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.073, right=0.972, bottom=0.163, top=0.77, wspace=0.38)
    fig.text(0.073, 0.94, "USGS 3DEP  /  CUSHING, OKLAHOMA", color=teal, fontsize=10, weight="bold")
    fig.text(0.073, 0.869, "The steel rim reveals the tank’s capacity", fontsize=25, weight="bold")
    fig.text(0.073, 0.817, "A sunken floating roof and its exterior shell sampled in the same LiDAR survey",
             color=muted, fontsize=12)

    indices = np.flatnonzero(visible)
    ordered = indices[np.argsort(height[indices])]
    plan.set_facecolor("#eef3f6")
    cloud = plan.scatter(x[ordered], y[ordered], c=height[ordered], s=2.5, linewidths=0,
                         cmap="cividis", norm=Normalize(0, rim + 0.35))
    plan.add_patch(Circle((0, 0), radius, fill=False, edgecolor="white", linewidth=1.5,
                          linestyle="--", label="2023 NAIP fit"))
    plan.add_patch(Circle(offset, radius, fill=False, edgecolor=orange, linewidth=1.2,
                          label="LiDAR-aligned fit"))
    plan.plot(0, 0, "+", color="white", markersize=7)
    plan.plot(*offset, "+", color=orange, markersize=7)
    plan.annotate(f"{np.linalg.norm(offset):.2f} m center shift", xy=offset,
                  xytext=(-0.92 * radius, 0.51 * radius), color="white", weight="bold",
                  arrowprops={"arrowstyle": "->", "color": orange, "lw": 1.5},
                  bbox={"boxstyle": "round,pad=0.28", "facecolor": ink, "edgecolor": "none"})
    extent = radius + 10
    plan.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal",
             xlabel="Easting from NAIP center (m)", ylabel="Northing from NAIP center (m)")
    plan.set_title("A   Top-down elevation · EPSG:32614", loc="left", fontweight="bold", pad=11)
    plan.legend(loc="lower right", fontsize=8, facecolor=ink, labelcolor="white",
                edgecolor="none", framealpha=0.94)
    bar = fig.colorbar(cloud, ax=plan, fraction=0.045, pad=0.035)
    bar.set_label("Height above pad (m)")

    profile.scatter(distance[visible & ~pad], height[visible & ~pad], s=3, linewidths=0,
                    color="#4b7192", alpha=0.28)
    profile.scatter(distance[pad], height[pad], s=3, linewidths=0, color=teal, alpha=0.55)
    profile.axvspan(radius - 1, radius + 1, color=orange, alpha=0.20, linewidth=0)
    profile.hlines(rim, 0, radius, color="#b65116", linestyles="--", linewidth=1.1)
    profile.hlines(deck, 0, radius * 0.7, color="#456782", linestyles="--", linewidth=1)
    profile.text(1, rim + 0.55, f"Outer steel rim · h = {rim:.1f} m",
                 color="#9e4310", weight="bold")
    profile.text(1, deck + 0.48, f"Sunken floating roof · {deck:.1f} m",
                 color="#345470", weight="bold")
    profile.annotate("Exterior ground pad\nClass 2", xy=(radius + 6, 0.1),
                     xytext=(radius + 8, 4.25), ha="right", color=teal, weight="bold",
                     arrowprops={"arrowstyle": "->", "color": teal})
    profile.set(xlim=(0, radius + 12), ylim=(-1.25, rim + 2.6),
                xlabel="Distance from LiDAR-aligned center (m)", ylabel="Height above pad (m)")
    profile.yaxis.set_major_locator(MultipleLocator(3))
    profile.grid(axis="y", color="#e5ebf0", linewidth=0.8)
    profile.set_axisbelow(True)
    profile.set_title("B   Radial profile · all azimuths", loc="left", fontweight="bold", pad=11)
    fig.text(0.073, 0.052, f"r = {radius:.1f} m  ·  Geometric shell capacity πr²h = "
             f"{row['shell_capacity_bbl']:,.0f} bbl  ·  "
             f"LiDAR {row['lidar_acquisition_start']}  ·  Pad datum {ground:.2f} m NAVD88",
             color=muted, fontsize=9)
    fig.savefig(output, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    return {"plotted_returns": int(visible.sum()), "plotted_class_2_pad_returns": int(pad.sum())}


def main(argv=None):
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--qa", type=Path, default=DEFAULT_QA)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)
    records = json.loads(args.qa.read_text(encoding="utf-8"))["tanks"]
    network.set_network_enabled(False)
    source = EptSource(args.cache_dir, cache_only=True)
    try:
        row, points, fit, path = _select_tank(records, source)
    except ValueError as exc:
        parser.error(str(exc))
    offset, fit_count, before, after = fit
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plotted = _render(args.output, row, points, offset)
    receipt = {
        "tank_id": row["tank_id"], "lidar_project": source.project, "crs": METRIC_CRS,
        "lidar_date": row["lidar_acquisition_start"], "cache_file": path.name,
        "cache_sha256": sha256(path), "dpi": 300, "png_sha256": sha256(args.output),
        **{field: row[field] for field in ("center_x", "center_y", "radius_m", "ground_elev_m",
           "rim_elev_m", "interior_roof_elev_m", "rim_height_m", "shell_capacity_bbl",
           "ground_pts", "rim_pts", "interior_pts")},
        **plotted, "offset_east_m": float(offset[0]), "offset_north_m": float(offset[1]),
        "offset_m": float(np.linalg.norm(offset)), "diagnostic_rim_returns": fit_count,
        "median_abs_radial_residual_naip_m": before,
        "median_abs_radial_residual_aligned_m": after,
        "offset_basis": "Diagnostic fixed-radius fit; M4 production measurements use the NAIP center.",
    }
    receipt_text = json.dumps(receipt, indent=2) + "\n"
    args.output.with_suffix(".json").write_text(receipt_text, encoding="utf-8")
    print(receipt_text, end="")
    print(f"Rendered in {perf_counter() - started:.2f} s inside the CLI.")


if __name__ == "__main__":
    main()
