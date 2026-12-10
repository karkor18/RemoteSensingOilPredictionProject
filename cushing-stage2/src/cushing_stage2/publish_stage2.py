"""Publish the Stage 2 forensics, four 300-dpi figures and final Markdown report."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from .forensics import (CLOUD_AGE, ERROR, FORENSICS_CSV, FORENSICS_JSON, SEASONS, analyze,
                        forensics_outputs, load_inputs, write_outputs)
from .layover_ablation import LAYOVER_ABLATION
from .metrics import ablation_table
from .plot_shadow_demo import DEMO_FIGURE
from .progress import ROOT, finish_run, progress, project_lock
from .sentinel_checkpoints import _sha_file
from .splits import WEEK
from .train_models import (CALENDAR, FUSED, IMPORTANCE, LEVEL, MATRIX, MODELS, NOWCAST, PERSISTENCE, PHYSICS, PRED_LEVEL,
                           S2, SCALAR_MODELS, SCORES)

REPORT = "reports/STAGE2_FINAL_REPORT.md"
FIGURES = (
    "s2_hero_forecast_timeseries.png",
    "s2_ablation_ladder.png",
    "s2_feature_importance.png",
    "s2_error_forensics.png",
)
S1 = "s1_only_lgbm"
LADDER = (PHYSICS, S2, S1, FUSED)
LADDER_LABELS = ("Optical physics", "Sentinel-2", "Sentinel-1", "Sentinel-1 + 2")
MODEL_LABELS = {FUSED: "Satellite-only fusion", NOWCAST: "EIA-lag nowcast", S1: "Sentinel-1 only"}
INK, MUTED, TEAL, AMBER, STEEL, GRID = "#1a2533", "#52647a", "#087e82", "#aa5627", "#597994", "#dce3ea"
RIM_VH = "s1_ascending_rim_minus_interior_vh_db_14d"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
}


def _hero(oof, scores, dates):
    fig, ax = plt.subplots(figsize=(11.6, 4.8), layout="constrained")
    ax.set_title(f"Cushing crude stocks across {dates['fridays_per_model']} unseen Fridays",
                 loc="left", fontsize=17, pad=12)
    for model, color, width, order in ((S1, STEEL, 1.0, 2), (FUSED, TEAL, 1.5, 3)):
        series = oof.loc[oof.model.eq(model)].sort_values(WEEK)
        ax.plot(series[WEEK], series[PRED_LEVEL], color=color, linewidth=width, zorder=order,
                label=f"{MODEL_LABELS[model]} (R² {float(scores.loc[model, 'r2']):.3f})")
    actual = oof.loc[oof.model.eq(FUSED)].sort_values(WEEK)
    ax.plot(actual[WEEK], actual[LEVEL], color=INK, linewidth=1.65, zorder=4, label="Actual EIA stocks")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper right", ncol=3, fontsize=9)
    ax.set(xlabel="Week ending Friday", ylabel="Cushing crude stocks (million bbl)")
    ax.margins(y=0.18, x=0.015)
    locator = mdates.AutoDateLocator(minticks=5, maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.grid(axis="y")
    return fig


def _ladder(scores):
    have_baselines = SCALAR_MODELS[PHYSICS] in scores.index
    models, labels, colors = [], [], []
    if CALENDAR in scores.index:
        models.append(CALENDAR)
        labels.append("Calendar only")
        colors.append(MUTED)
    for model, label, color in zip(LADDER, LADDER_LABELS, (GRID, "#9aafbe", STEEL, TEAL), strict=True):
        if have_baselines and model in SCALAR_MODELS:
            models.append(SCALAR_MODELS[model])
            labels.append(f"{label} · scalar")
            colors.append("#9aafbe")
            label += " · shadow fit"
            color = TEAL
        models.append(model)
        labels.append(label)
        colors.append(color)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.7 if have_baselines else 4.6), layout="constrained")
    fig.suptitle("Cushing stock accuracy across the sensor ladder", x=0.025, ha="left", fontsize=17, weight="bold")
    for ax, metric, title, unit in zip(axes, ("mae_mmbbl", "r2"), ("Mean absolute error", "Coefficient of determination"),
                                       ("MAE (million bbl)", "R²")):
        vals = scores.loc[models, metric].astype(float)
        bars = ax.barh(labels, vals, color=colors, height=0.62)
        ax.bar_label(bars, fmt="%.3f" if metric == "r2" else "%.2f", padding=4, fontsize=9)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set(xlabel=unit)
        ax.set_title(title, loc="left", pad=9)
        ax.invert_yaxis()
        ax.margins(x=0.20)
        ax.grid(axis="x")
    return fig


def _importance(importance):
    top = importance.head(12)
    fig, ax = plt.subplots(figsize=(11.6, 5.5), layout="constrained")
    title = ("Ascending SAR rim contrast leads the fused model" if top.iloc[0].feature == RIM_VH
             else "Leading inputs to the fused satellite model")
    ax.set_title(title, loc="left", fontsize=17, pad=12)
    labels = top["feature"].str.replace("s1_ascending_", "S1 asc. ", regex=False)
    labels = labels.str.replace("s1_descending_", "S1 desc. ", regex=False)
    labels = labels.str.replace("s2_", "S2 ", regex=False).str.replace("_", " ")
    bars = ax.barh(labels, top["mean_gain"], color=[TEAL if name == RIM_VH else STEEL
                                                   for name in top["feature"]], height=0.63)
    ax.bar_label(bars, labels=[f"{gain:,.0f}" for gain in top["mean_gain"]], padding=4, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean LightGBM split gain across folds")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.margins(x=0.14)
    ax.grid(axis="x")
    return fig


def _error_figure(summary, rows):
    fig, (season, residual) = plt.subplots(1, 2, figsize=(11.6, 4.8), layout="constrained",
                                           gridspec_kw={"width_ratios": [1, 1.35]})
    fig.suptitle("Held-out errors by season and stock level", x=0.025, ha="left", fontsize=17, weight="bold")
    index = np.arange(len(SEASONS))
    for model, color, offset in ((FUSED, TEAL, -0.19), (NOWCAST, AMBER, 0.19)):
        groups = summary.loc[summary.model.eq(model) & summary.dimension.eq("season")].set_index("regime")
        season.bar(index + offset, groups.loc[list(SEASONS), "mae_mmbbl"].astype(float),
                   width=0.36, color=color, label=MODEL_LABELS[model])
        errors = rows.loc[rows.model.eq(model)]
        residual.scatter(errors[LEVEL], errors[ERROR], color=color, alpha=0.53, s=12, linewidths=0,
                         label=MODEL_LABELS[model])
    season.set_xticks(index, [f"{label.split()[0]}\n{label.split()[1]}" for label in SEASONS])
    season.set_ylabel("MAE (million bbl)")
    season.set_title("Meteorological season", loc="left", pad=9)
    season.legend(loc="upper center", fontsize=8)
    season.margins(y=0.38)
    season.grid(axis="y")
    residual.axhline(0, color=INK, linewidth=0.8)
    for bound in (30, 50):
        residual.axvline(bound, color=MUTED, linewidth=0.8, linestyle="--")
    residual.set(xlabel="Actual EIA stocks (million bbl)", ylabel="Predicted − actual (million bbl)")
    residual.set_title("Inventory regimes at 30 and 50 million bbl", loc="left", pad=9)
    residual.grid(axis="y")
    return fig


def _render(draw, *args):
    with plt.rc_context(STYLE), BytesIO() as buffer:
        fig = draw(*args)
        try:
            fig.savefig(buffer, format="png", dpi=300, facecolor="white")
            return buffer.getvalue()
        finally:
            plt.close(fig)


def _report(scores, importance, forensics, fold_count, *, has_demo=False, layover=None):
    date_range = f"{forensics['first_friday']} through {forensics['last_friday']}"
    weeks = forensics["fridays_per_model"]
    table = ablation_table(scores.reset_index().to_dict("records"))
    layover_summary = "The headline scores use the original SAR masks. A matched layover result is pending."
    if layover is not None:
        layover_summary = ablation_table({"model": name, **row} for name, row in layover["scores"].items())

    findings = []
    for model in (FUSED, NOWCAST):
        findings.extend([f"### {MODEL_LABELS[model]}", ""])
        for dimension, title in (("season", "Season"), ("cloud_gap", "Cloud gap"), ("inventory_regime", "Inventory")):
            groups = [group for group in forensics["regime_summary"]
                      if group["model"] == model and group["dimension"] == dimension and group["weeks"]]
            worst = max(groups, key=lambda group: group["mae_mmbbl"])
            findings.append(f"- {title} MAE was highest for **{worst['regime']}** "
                            f"at {worst['mae_mmbbl']:.2f} million bbl "
                            f"over {worst['weeks']} weeks (bias {worst['bias_mmbbl']:+.2f} million bbl).")
        miss = forensics["largest_absolute_misses"][model][0]
        cloud = miss[CLOUD_AGE]
        cloud_text = f"{cloud:.1f} days" if cloud is not None else "unknown"
        ascending = miss["s1_ascending_pass_count_14d"]
        descending = miss["s1_descending_pass_count_14d"]
        sar_text = ", ".join(f"{value:g} {orbit}" if value is not None else f"unknown {orbit}"
                             for orbit, value in (("ascending", ascending), ("descending", descending)))
        findings.extend([f"- The largest miss was {miss[WEEK]}. The model estimated {miss[PRED_LEVEL]:.2f} "
                         f"million bbl versus {miss[LEVEL]:.2f} million bbl actual "
                         f"(residual {miss[ERROR]:+.2f}). Clear-pass age was {cloud_text}, "
                         f"with {sar_text} SAR passes in the 14-day window.", ""])

    mae = scores["mae_mmbbl"].astype(float)
    r2 = scores["r2"].astype(float)
    rim = importance.loc[importance.feature.eq(RIM_VH)]
    lead = (f"The largest mean split gain belonged to `{RIM_VH}` "
            f"({rim.iloc[0].mean_gain:,.0f}, present in {int(rim.iloc[0].folds_with_feature)} folds)."
            if not rim.empty and importance.iloc[0].feature == RIM_VH else
            f"The highest-gain feature was `{importance.iloc[0].feature}`.")
    if SCALAR_MODELS[PHYSICS] in scores.index:
        optical = [
            "The scalar baselines and the simulator variants use the same training folds and held-out Fridays. "
            "The physics model uses the scalar darkening proxy when a fit is unavailable. Sentinel-2 and fused "
            "LightGBM can use estimated fill, fit quality and capacity-weighted fitted coverage.",
            "",
        ]
        if has_demo:
            optical.extend([f"![Three fitted roof shadows and real Sentinel-2 patches](figures/{Path(DEMO_FIGURE).name})", ""])
    else:
        optical = ["The optical ablation uses scalar reflectance statistics from 10 m pixels. Clear spatial "
                   "brightness patches are required to test the directional roof-shadow pattern.", ""]
    return "\n".join([
        "# Stage 2 final report", "",
        f"The walk-forward evaluation covers **{weeks} unseen Fridays** in **{fold_count} folds**, {date_range}. "
        f"The satellite-only Sentinel-1/2 model achieved **{mae[FUSED]:.2f} million bbl MAE** "
        f"and **R² {r2[FUSED]:.3f}** with zero EIA-lag inputs. It uses satellite measurements and calendar seasonality. "
        f"Sentinel-1 alone reached {mae[S1]:.2f} million bbl MAE and R² {r2[S1]:.3f}.", "",
        f"![Actual EIA stocks and held-out satellite predictions](figures/{FIGURES[0]})", "",
        "## Ablation on identical held-out weeks", "",
        "MAE is in million barrels. Radar-active weeks have at least one usable Sentinel-1 pass across both "
        "orbits in the prior 14 days. The two columns score the same predictions without refitting. "
        "The calendar-only model uses annual sine and cosine on the same folds.", "",
        table, "", "[Full ablation CSV](s2_m3_ablation_table.csv)", "",
        f"![Progressive sensor ladder with MAE and R²](figures/{FIGURES[1]})", "",
        f"With prior EIA stocks available, persistence had {mae[PERSISTENCE]:.2f} million bbl MAE. "
        f"The fitted EIA-lag nowcast had {mae[NOWCAST]:.2f} million bbl MAE. "
        "The lag-based models use the prior Friday's stock from the EIA snapshot. "
        "Historical publication vintages and satellite first availability were unavailable, so these scores "
        "describe retrospective walk-forward evaluation under the recorded acquisition cutoff.", "",
        "## What the sensors contributed", "",
        f"{lead} A metallic shell and roof can produce strong C-band returns through double-bounce scattering. "
        "The rim-minus-interior contrast is consistent with sensitivity to tank geometry and roof level. "
        "Split gain measures usefulness within the fitted model, including correlations among features.", "",
        *optical,
        f"![Top twelve mean LightGBM gains with the SAR rim contrast highlighted](figures/{FIGURES[2]})", "",
        "## SAR layover check", "",
        layover_summary, "",
        "The layover comparison matches scene/tank pairs and folds. Its radar-active subset requires "
        "usable radar coverage in both mask variants.", "",
        "## Error forensics", "",
        "Cloud-gap groups use the capacity-weighted clear-pass age, with a separate group for unknown ages. "
        "Inventory groups use the actual Friday level. Regime results are descriptive and sample sizes vary.", "",
        *findings,
        f"![Seasonal MAE and stock residuals by inventory regime](figures/{FIGURES[3]})", "",
        f"[Full regime breakdown]({Path(FORENSICS_CSV).name}) · "
        f"[Ten largest misses per model and coverage context]({Path(FORENSICS_JSON).name})", "",
        "## Weekly Friday estimates", "",
        "The live CLI fits the same two model specifications on labeled feature rows strictly before the "
        "Friday being scored. The receipt records the feature date, current Friday cutoff, training span, "
        "sensor coverage and EIA-lag provenance. Use the run commands in the "
        "[Stage 2 README](../README.md#run-s2-m4-on-windows).", "",
    ]).encode("utf-8")


def publish(root):
    oof, matrix = load_inputs(root)
    forensics, summary, errors = analyze(oof, matrix)
    dates = errors.loc[errors.model.eq(FUSED), WEEK].tolist()
    with (root / SCORES).open(encoding="utf-8", newline="") as stream:
        scores = pd.DataFrame(csv.DictReader(stream)).set_index("model")
    if not scores.index.is_unique:
        raise ValueError("The M3 ablation scores contain duplicate models.")
    scalar = set(SCALAR_MODELS.values()).intersection(scores.index)
    if (scalar and scalar != set(SCALAR_MODELS.values())) or set(scores.index) != set(MODELS) | scalar:
        raise ValueError("The M3 scores do not contain a complete ablation.")
    for model in scores.index:
        if oof.loc[oof.model.eq(model), WEEK].sort_values().tolist() != dates:
            raise ValueError(f"{model} does not share the fused model's OOF Fridays.")
    if not scores["oof_weeks"].astype(int).eq(len(dates)).all():
        raise ValueError("The M3 ablation scores do not match the held-out Friday count.")
    importance = pd.read_csv(root / IMPORTANCE).query("model == @FUSED")
    importance = importance.sort_values("mean_gain", ascending=False, kind="stable")
    if importance.empty:
        raise ValueError("No fused model feature importance in the M3 outputs.")

    files = forensics_outputs(forensics, summary)
    plots = ((_hero, oof, scores, forensics), (_ladder, scores), (_importance, importance),
             (_error_figure, summary, errors))
    with progress("Rendering 300 dpi figures", total=len(FIGURES), unit="figure") as bar:
        for name, (draw, *args) in zip(FIGURES, plots, strict=True):
            bar.set_postfix_str(name, refresh=False)
            files[f"reports/figures/{name}"] = _render(draw, *args)
            bar.update()
    layover_path = root / LAYOVER_ABLATION
    layover = json.loads(layover_path.read_text(encoding="utf-8")) if layover_path.is_file() else None
    if layover is not None and layover["matrix_sha256"] != _sha_file(root / MATRIX):
        layover = None
    files[REPORT] = _report(scores, importance, forensics, oof["fold"].nunique(),
                            has_demo=(root / DEMO_FIGURE).is_file(), layover=layover)
    write_outputs(root, files)
    return files.keys()


def main(argv=None, *, root: Path = ROOT) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    try:
        with project_lock(root, name="m4-publication", blocking=False):
            outputs = publish(root)
            finish_run(root, "S2-M4", completed=("report",))
    except (OSError, KeyError, ValueError) as exc:
        print(f"M4 publication failed: {exc}", file=sys.stderr)
        return 1
    for path in outputs:
        print(root / path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
