"""Publish the Stage 1 evaluation report and four 300 dpi figures."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import matplotlib
import numpy as np
import shapely

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .benchmark_registry import AUTO_FILE, BENCHMARK, EIA_SOURCE
from .common import sha256
from .export_registry import FINAL, M3_RUN, NAME, PROCESSED, REPORTS, ROOFS

COLORS = ("#008983", "#b85830")
ROOF_LABELS = ("External floating roof", "Fixed or domed roof")
INK, GRAY = "#162b3a", "#647888"
FIGURES = (
    "cushing_hero_map.png", "lidar_geometry_distributions.png",
    "capacity_benchmark.png", "m3_detection_summary.png",
)
REPORT = REPORTS / "STAGE1_FINAL_REPORT.md"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_figure(fig, output):
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


def polish(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#dce5e9", linewidth=0.7)


def hero_map(tanks, output):
    min_x, min_y, max_x, max_y = tanks.total_bounds
    origin = np.floor(np.array([min_x, min_y]) / 1000) * 1000
    west, south, east, north = (tanks.total_bounds - np.tile(origin, 2)) / 1000
    fig = plt.figure(figsize=(11, 7), layout="constrained")
    plan = fig.add_subplot(121)
    view = fig.add_subplot(122, projection="3d", proj_type="ortho")
    highest = float(tanks.rim_height_m.max())
    for roof, color in zip(ROOFS, COLORS):
        rows = tanks[tanks.roof_type.eq(roof)]
        planar_x = (rows.center_x - origin[0]) / 1000
        planar_y = (rows.center_y - origin[1]) / 1000
        measured = rows.rim_height_m.notna()
        plan.scatter(planar_x[measured], planar_y[measured], s=10, c=color, linewidth=0, zorder=3)
        plan.scatter(planar_x[~measured], planar_y[~measured], marker="x", s=18, c=color, zorder=4)
        for tank in rows[measured].itertuples():
            ring = (np.asarray(tank.geometry.exterior.coords)[:-1:8, :2] - origin) / 1000
            ring = np.vstack((ring, ring[0]))
            base = np.column_stack((ring, np.zeros(len(ring))))
            top = np.column_stack((ring, np.full(len(ring), tank.rim_height_m)))
            walls = np.stack((base[:-1], base[1:], top[1:], top[:-1]), axis=1)
            view.add_collection3d(Poly3DCollection([*walls, top[:-1]], facecolors=color,
                                                   edgecolors="none", alpha=0.85))
        view.scatter(planar_x[~measured], planar_y[~measured], 0, marker="x", c=color, s=16)
    plan.set(xlabel=f"East of {origin[0] / 1000:,.0f} km (km)",
             ylabel=f"North of {origin[1] / 1000:,.0f} km (km)", title="Verified rim centers")
    plan.set_aspect("equal")
    polish(plan, axis="both")
    view.set(xlim=(west, east), ylim=(south, north), zlim=(0, highest * 1.08),
             xlabel="Easting offset (km)", ylabel="Northing offset (km)", zlabel="Rim height (m)",
             title="Shells above local pad · 60× vertical exaggeration")
    view.set_box_aspect((east - west, north - south, highest * 1.08 * 0.060))
    view.view_init(elev=30, azim=-62)
    fig.suptitle(f"Cushing tank registry | {len(tanks)} verified rims", fontweight="bold", color=INK)
    plan.legend(handles=[Patch(color=color, label=name) for color, name in zip(COLORS, ROOF_LABELS)],
                title="× indicates unresolved height", frameon=False, loc="upper left")
    save_figure(fig, output)


def geometry_distributions(tanks, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    series = (
        (tanks.radius_m, "Fitted radius (m)", "Radius"),
        (tanks.rim_height_m, "Pad-to-rim height (m)", "Rim height"),
        (tanks.shell_capacity_bbl / 1000, "Shell capacity (thousand bbl)", "Individual capacity"),
    )
    axes[1].axvspan(12, 18, color="#f0cb78", alpha=0.55, label="12–18 m crude reference")
    for ax, (values, unit, title) in zip(axes, series):
        measured = values.dropna()
        ax.hist(measured, bins=18, facecolor=COLORS[0], edgecolor="white", linewidth=0.65)
        ax.set(title=f"{title} · n={len(measured)}", xlabel=unit, ylabel="Tanks")
        polish(ax)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Cushing | Measured shell dimensions and capacity", fontweight="bold", color=INK)
    save_figure(fig, output)


def capacity_chart(benchmark, output):
    fig, ax = plt.subplots(figsize=(8, 5.3), layout="constrained")
    gt, auto, eia = (benchmark[name] for name in ("human_verified", "automated_yolo", "eia"))
    bases = np.zeros(2)
    for roof, color, label in zip(ROOFS, COLORS, ROOF_LABELS):
        volumes = [inventory["by_roof_type"][roof]["shell_capacity_million_bbl"] or 0
                   for inventory in (gt, auto)]
        ax.bar([0, 1], volumes, bottom=bases, color=color, width=0.65, label=label)
        bases += volumes
    eia_values = [eia["net_available_shell_million_bbl"], eia["working_million_bbl"]]
    ax.bar([2, 3], eia_values, color=GRAY, width=0.65, label="EIA aggregate")
    for i, value in enumerate([gt["shell_capacity_million_bbl"], auto["shell_capacity_million_bbl"],
                               *eia_values]):
        ax.annotate(f"{value:.2f}" if value is not None else "Unavailable",
                    (i, value or 0), xytext=(0, 4), textcoords="offset points", ha="center", color=INK)
    measured = [f"{x['measured_count']}/{x['tank_count']} measured" for x in (gt, auto)]
    ax.set_xticks(range(4), [f"Verified GT\n{measured[0]}", f"Raw YOLO\n{measured[1]}",
                            "EIA shell\nMarch 2024", "EIA working\nMarch 2024"])
    ax.set(ylabel="Capacity (million bbl)", ylim=(0, max(*bases, *eia_values) * 1.25))
    ax.legend(frameon=False, loc="upper center", ncols=3, fontsize=8.5)
    polish(ax)
    fig.suptitle("Cushing | Geometric shell volume and EIA storage capacity",
                 fontweight="bold", color=INK)
    save_figure(fig, output)


def detection_chart(test, output):
    fig, (ap, matrix_ax) = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
    labels = ["mAP50", "mAP50–95"]
    scores = [test["mask"][key] for key in ("mAP50", "mAP50-95")]
    bars = ap.bar(labels, scores, width=0.55, color=COLORS[0])
    ap.bar_label(bars, fmt="%.3f", padding=4)
    ap.set(title="Mask average precision", ylabel="Average precision", ylim=(0, 1.04))
    polish(ap)
    confusion = test["roof_confusion_matrix"]
    counts = np.asarray(confusion["counts"])
    names = dict(zip(ROOFS, ("Floating", "Fixed or domed"))) | {"background": "Background"}
    axes_labels = [names[label] for label in confusion["labels"]]
    matrix_ax.imshow(counts, cmap="Blues", vmin=0, vmax=counts.max())
    for (i, j), value in np.ndenumerate(counts):
        matrix_ax.text(j, i, str(value), va="center", ha="center",
                       color="white" if value > counts.max() * 0.6 else INK)
    matrix_ax.set_xticks(range(len(axes_labels)), axes_labels, rotation=20, ha="right")
    matrix_ax.set_yticks(range(len(axes_labels)), axes_labels)
    matrix_ax.set(title="Roof confusion · box IoU matching", xlabel="Ground-truth class",
                  ylabel="Predicted class")
    fig.suptitle("YOLO26-seg | Independent blind test", fontweight="bold", color=INK)
    save_figure(fig, output)


def report_markdown(tanks, qa, benchmark, val, test):
    gt, auto, eia = (benchmark[name] for name in ("human_verified", "automated_yolo", "eia"))
    pairs = benchmark["matched_pairs_with_both_heights"]
    float_roof, fixed_roof = (gt["by_roof_type"][roof] for roof in ROOFS)
    rows = qa["tanks"]
    flags = Counter(flag for row in rows for flag in row["qa_flags"])
    unresolved = [r for r in rows if r["rim_height_m"] is None]
    sensitivity = [row["height_sensitivity_m"] for row in rows if row["height_sensitivity_m"] is not None]
    start = min(row["lidar_acquisition_start"] for row in rows if row["lidar_acquisition_start"])
    end = max(row["lidar_acquisition_end"] for row in rows if row["lidar_acquisition_end"])
    acquisition = start if start == end else f"{start} to {end}"
    measured_between = tanks.rim_height_m.between(12, 18).sum()
    total = gt["shell_capacity_million_bbl"]
    audit = qa["m3_full_scene"]

    def ap(receipt, series):
        return " / ".join(f"{receipt[series][key]:.5f}" for key in ("mAP50", "mAP50-95"))

    def value(number, signed=False):
        if number is None:
            return "unavailable"
        return f"{number:+.3f}%" if signed else f"{number:.3f}"

    def stats(series, factor=1):
        minimum, median, maximum = (series / factor).quantile([0, 0.5, 1])
        return f"{median:,.2f} median ({minimum:,.2f}–{maximum:,.2f} range)"

    def roof_line(roof, name):
        count, measured = roof["tank_count"], roof["measured_count"]
        volume = roof["shell_capacity_million_bbl"]
        return f"- **{name}.** {count} verified ({measured} with measured capacity), " \
               f"{volume:.3f} million bbl and {100 * volume / total:.2f}% of measured GT capacity."

    def inventory_line(inventory, label):
        floating, fixed = (inventory["by_roof_type"][roof] for roof in ROOFS)
        return (f"- **{label}.** {inventory['tank_count']} rims "
                f"({floating['tank_count']} floating, {fixed['tank_count']} fixed or domed). "
                f"{inventory['measured_count']} measured for "
                f"{value(inventory['shell_capacity_million_bbl'])} million bbl "
                f"({value(floating['shell_capacity_million_bbl'])} floating, "
                f"{value(fixed['shell_capacity_million_bbl'])} fixed or domed). "
                f"{inventory['unresolved_count']} capacities are unresolved.")

    fixed_confusion = test["roof_confusion_matrix"]["counts"]
    return f"""# Cushing Stage 1 evaluation | Chapter 1

The registry contains **{len(tanks)} human-verified steel rims**. Revised M4 LiDAR measurements resolve **{gt['measured_count']} heights** and **{total:.3f} million bbl** of geometric shell capacity. The raw YOLO inventory has **{auto['tank_count']} detections**. Its measured-capacity delta is **{value(benchmark['automated_vs_verified_measured_delta_pct'], signed=True)}** versus the verified inventory.

[Project files](../PROJECT_FILES.md) · [Benchmark receipt](m5_auto_vs_gt_benchmark.json) · [GeoJSON](../data/final/{NAME}.geojson) · [GeoParquet](../data/final/{NAME}.parquet) · [Per-tank QA](../data/final/{NAME}_qa.json)

## Detection and roof classification

YOLO26-seg validation used 23 chips and 76 instances. Blind testing used 25 unseen chips and 107 instances. Validation mask mAP50 / mAP50–95 was **{ap(val, 'mask')}** and box mAP was **{ap(val, 'box')}**. Blind mask mAP was **{ap(test, 'mask')}** and box mAP was **{ap(test, 'box')}**. The box-IoU roof confusion matrix classified {fixed_confusion[0][0]}/99 floating roofs and {fixed_confusion[1][1]}/8 fixed or domed roofs correctly. Two fixed roofs were assigned to the floating class. The eight fixed roofs limit the precision of that class result. [M3 sign-off](MILESTONE_3.md)

The 2,584-chip stitched audit matched **{audit['matched']}/{len(tanks)} ({100 * audit['matched'] / len(tanks):.2f}%)** at polygon IoU ≥ {audit['match_iou_min']:.2f}. YOLO missed one small verified fixed roof and found one genuine unmapped fixed-roof tank by a pipeline manifold. The other three YOLO-only detections were false positives. Five matched fixed roofs were predicted as floating. The canonical file retains the reviewed roof labels and uses the matched model score for confidence. Confidence is null for the single unmatched verified rim. [Full-scene QGIS audit](MILESTONE_3.md#full-scene-inference-and-qgis-audit)

![Blind-test mask AP and roof confusion](figures/m3_detection_summary.png)

## Circle geometry and LiDAR

Circles were fitted to verified 2023 NAIP outlines in UTM zone 14N. M4 measured the pad-to-shell-rim height from bounded USGS 3DEP point queries using the exterior ground plane and sector-supported rim returns. Fixed or domed roofs use the eave. Elevations are in metres, with the source NAVD88 / GEOID18 reference inferred preserved in EPT. The verified measurements use returns dated {acquisition}. Differences between point and imagery years appear in the QA flags. [Vertical provenance](../manifests/ept/vertical-reference.json)

- Radius was {stats(tanks.radius_m)} m. Median original-outline circularity was {tanks.circularity.median():.5f}. Median fitted-circle IoU was {np.median([row['fit_iou'] for row in rows]):.5f}. Reviewed outlines were already near-circular.
- Height was {stats(tanks.rim_height_m)} m. **{measured_between}/{gt['measured_count']}** measured rims fell within the 12–18 m crude reference band. Capacity was {stats(tanks.shell_capacity_bbl, 1000)} thousand bbl per measured tank.
- M4 recorded partial rim support on {flags['partial_rim_support']} tanks and widened rim search on {flags['rim_search_widened']}. Sampling sensitivity was available on {len(sensitivity)} tanks, with a median of {np.median(sensitivity):.2f} m and {sum(x > 1 for x in sensitivity)} values above 1 m. This measures sensitivity to sampling choices. Independent surveyed height accuracy remains unverified.
- **{len(unresolved)}** verified rims have null height and capacity. Their reasons include sparse or inconsistent rim support, ambiguous floating deck returns and an unresolved low rim. All verified rim footprints remain in the registry.

![Verified rims and 3D shell profiles](figures/cushing_hero_map.png)

![Radius, rim height and individual capacity](figures/lidar_geometry_distributions.png)

## End-to-end capacity benchmark

{inventory_line(gt, 'Human verified')}
{inventory_line(auto, 'Raw YOLO')}
- **EIA, {eia['survey_date']}.** {eia['net_available_shell_million_bbl']:.3f} million bbl net available shell and {eia['working_million_bbl']:.3f} million bbl working capacity. The underlying workbook supplies hub totals. The earlier approximately {eia['approximate_shell_context_million_bbl']} million bbl shell reference was a rough estimate. [EIA storage capacity release](https://www.eia.gov/petroleum/storagecapacity/) · [Workbook transcription](../manifests/eia-benchmark.json)

The raw comparison passed all 434 stitched polygons, including the four YOLO-only detections, to the same M4 code and 3DEP source. The aggregate YOLO delta is **{value(benchmark['automated_vs_verified_measured_delta_pct'], signed=True)}** across measured shells in each inventory. Across **{pairs['count']} matched pairs with both capacities**, the comparison is {value(pairs['auto_million_bbl'])} million bbl YOLO vs. {value(pairs['gt_million_bbl'])} million bbl verified (**{value(pairs['automated_vs_verified_delta_pct'], signed=True)}**). Differences in measurement coverage affect the aggregate comparison.

The verified geometric sum differs from EIA net available shell by **{value(benchmark['gt_vs_eia_net_available_shell_delta_pct'], signed=True)}**. The exterior cylinder model uses πr²h up to the measured rim. It includes space associated with freeboard and roof travel. Auxiliary tanks and differences in facility, product and survey boundaries can also affect the comparison. EIA working capacity uses safe fill and excludes unusable tank-bottom heel. The public totals give no facility-level reconciliation of the difference. [EIA working capacity and tank bottoms](https://www.eia.gov/todayinenergy/detail.php?id=67866)

![GT and YOLO shell capacity compared with EIA](figures/capacity_benchmark.png)

## Stage 2 handoff

{roof_line(float_roof, 'External floating roofs eligible for roof-level tracking')}
{roof_line(fixed_roof, 'Fixed or domed roofs with unobserved liquid levels')}

The shares use the **{total:.3f} million bbl measured GT denominator**. Unresolved floating-roof capacities leave the full-inventory shares undetermined. The 2023→2025 NAIP audit recorded one-for-one rim persistence. `active_2025` records that evidence of presence, with no per-tank operating-status records. Sentinel-1/2 retrieval coverage and fill accuracy will be evaluated in Stage 2. [NAIP audit](M1_TIFF_AND_QGIS.md)
"""


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    registry = FINAL / f"{NAME}.parquet"
    qa_path = FINAL / f"{NAME}_qa.json"
    benchmark = read_json(BENCHMARK)
    provenance = benchmark["inputs_sha256"]
    actual = (sha256(registry), sha256(qa_path), sha256(EIA_SOURCE), sha256(AUTO_FILE))
    expected = (provenance["registry"], provenance["registry_qa"], provenance["eia_manifest"],
                benchmark["automated_output_sha256"])
    if actual != expected:
        raise ValueError("Milestone 5 inputs differ from the benchmark receipt. Rerun the benchmark.")
    tanks, qa = gpd.read_parquet(registry), read_json(qa_path)
    val_path = M3_RUN / "yolo26s-seg/baseline/full/val_metrics.json"
    test_path = M3_RUN / "blind/test_metrics.json"
    if not test_path.is_file():
        test_path = PROCESSED / "m3/kaggle_output/cushing-m3/blind/test_metrics.json"
    val, test = read_json(val_path), read_json(test_path)
    if val["checkpoint_sha256"] != test["checkpoint_sha256"]:
        raise ValueError("Validation and blind receipts refer to different checkpoints.")
    report = report_markdown(tanks, qa, benchmark, val, test)
    folder = REPORTS / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".m5-publication-", dir=REPORTS) as work:
        staged = Path(work)
        jobs = ((hero_map, tanks), (geometry_distributions, tanks),
                (capacity_chart, benchmark), (detection_chart, test))
        for i, ((render, data), name) in enumerate(zip(jobs, FIGURES), start=1):
            render(data, staged / name)
            print(f"Figures [{'#' * i}{'-' * (len(FIGURES) - i)}] {i}/{len(FIGURES)} · {name}", flush=True)
        staged_report = staged / REPORT.name
        staged_report.write_text(report, encoding="utf-8")
        for name in FIGURES:
            (staged / name).replace(folder / name)
        staged_report.replace(REPORT)
    print(f"Report written to {REPORT}")


if __name__ == "__main__":
    main()
