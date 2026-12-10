"""Build capacity-weighted Friday features from the two merged M1 observation tables."""

from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyproj import Proj, Transformer

from .progress import ROOT, finish_run, progress, project_lock, write_bytes, write_json
from .registry import DEFAULT_REGISTRY, FLOATING_ROOF, load_registry
from .shadow_sim import Cylinder, PixelGrid, match_shadow

WEEK = "week_ending_friday"
TIME = "datetime_utc"
KNOWN = "eligible_utc"
WINDOWS = (7, 14)
ORBITS = ("ascending", "descending")
CLEAR_FRACTION = 0.5
S2_PATCH_FILE = "data/processed/s2_tank_patches.parquet"
S2_OBSERVATIONS = "data/processed/s2_tank_observations.parquet"
BBL_PER_M3 = 6.28981  # Stage 1 geometric shell convention.
COMMON = ["item_id", "tank_id", TIME, "valid_pixel_count"]
S2_COLUMNS = [*COMMON, "valid_pixel_frac", "exterior_valid_pixel_count", "brightness_mean",
              "exterior_brightness_median", "solar_elevation_deg", "solar_azimuth_deg"]
S1_COLUMNS = [*COMMON, "orbit_state", "relative_orbit", "vv_db_mean", "vh_db_mean", "vh_vv_ratio_db",
              "rim_vv_db_mean", "rim_vh_db_mean", "rim_valid_pixel_count"]
SIM = ["sim_fill_frac", "sim_r2", "sim_rmse"]
OPTICAL = ["pad_brightness_ratio", "darkening_index", "darkening_east", "darkening_north",
           "solar_elevation_deg", *SIM]
SAR = ["vv_db", "vh_db", "vh_vv_ratio_db", "rim_minus_interior_vv_db", "rim_minus_interior_vh_db"]
SAR_FEATURES = [*SAR, *[f"{name}_{stat}" for name in SAR for stat in ("anomaly", "z")]]


def prepare_tanks(registry: pd.DataFrame) -> pd.DataFrame:
    """Construct simulation and weight columns without changing the Stage 1 handoff."""
    cols = ["center_x", "center_y", "radius_m", "rim_height_m", "shell_capacity_bbl"]
    tanks = registry.loc[registry.roof_type.eq(FLOATING_ROOF), ["tank_id", *cols]].set_index("tank_id").astype(float)
    if (tanks.empty or tanks.index.hasnans or not tanks.index.is_unique or not np.isfinite(tanks[cols[:3]]).all().all()
            or (tanks.radius_m <= 0).any()):
        raise ValueError("Expected floating roofs with unique IDs, finite UTM centers and positive radii.")
    for col in ("rim_height_m", "shell_capacity_bbl"):
        measured = tanks[col].dropna()
        if (measured <= 0).any() or not np.isfinite(measured).all():
            raise ValueError(f"Invalid measured {col}.")
    median = tanks.rim_height_m.median()
    if not np.isfinite(median):
        raise ValueError("Imputation requires a measured floating-roof rim height.")
    tanks["height_imputed"] = tanks.rim_height_m.isna()
    tanks["sim_height_m"] = tanks.rim_height_m.fillna(median)
    tanks["capacity_imputed"] = tanks.shell_capacity_bbl.isna()
    tanks["weight_bbl"] = tanks.shell_capacity_bbl.fillna(np.pi * tanks.radius_m**2 * tanks.sim_height_m * BBL_PER_M3)
    # M1's pvlib azimuth uses true north. Pixel columns/rows use UTM grid north.
    lon, lat = Transformer.from_crs(32614, 4326, always_xy=True).transform(
        tanks.center_x.to_numpy().tolist(), tanks.center_y.to_numpy().tolist())
    tanks["convergence_deg"] = Proj("EPSG:32614").get_factors(lon, lat).meridian_convergence
    return tanks


def _observations(obs, tanks, required):
    optional = [k for k in ("date_utc", "first_available_utc") if k in obs]
    frame = obs[[*required, *optional]].reset_index(drop=True).copy()
    frame[TIME] = pd.to_datetime(frame[TIME], utc=True)
    if frame[["item_id", "tank_id", TIME]].isna().any().any() or not frame.tank_id.isin(tanks.index).all():
        raise ValueError("Observation has a missing scene/time or an unknown tank ID.")
    if frame.duplicated(["item_id", "tank_id"]).any():
        raise ValueError("Duplicate M1 item_id/tank_id observation.")
    if "date_utc" in frame and not frame[TIME].dt.normalize().eq(pd.to_datetime(frame.date_utc, utc=True)).all():
        raise ValueError("date_utc disagrees with UTC acquisition time.")
    frame[KNOWN] = frame[TIME]
    if "first_available_utc" in frame:
        available = pd.to_datetime(frame.first_available_utc, utc=True)
        # Unknown availability in an availability-dated handoff is ineligible.
        frame[KNOWN] = frame[TIME].where(frame[TIME] >= available, available)
    return frame.loc[(frame.valid_pixel_count > 0) & frame[KNOWN].notna()].copy()


def _unique_passes(frame, orbit_keys=()):
    # M1 retains overlapping items. One tank gets one vote per acquisition,
    # including when a later product version has a higher valid pixel count.
    keys = ["tank_id", TIME, *orbit_keys]
    order = [*keys, KNOWN, "valid_pixel_count", "item_id"]
    return frame.sort_values(order, ascending=[True] * len(keys) + [True, False, True]).drop_duplicates(keys)


def read_patches(path: Path, *, tank_ids: list[str] | None = None) -> pd.DataFrame:
    names = pq.read_schema(path).names
    values = (["visible_brightness", "scl_clear_mask", "pixel_size", "date_utc"]
              if "visible_brightness" in names else ["brightness"])
    filters = [("tank_id", "in", tank_ids)] if tank_ids is not None else None
    return pd.read_parquet(path, columns=["item_id", "tank_id", "x0", "y0", *values], filters=filters)


def patch_image_grid(row) -> tuple[np.ndarray, PixelGrid]:
    """Decode a patch's reflectance and exact upper-left corner."""
    modern = hasattr(row, "visible_brightness")
    image = np.asarray(np.stack(row.visible_brightness if modern else row.brightness), dtype=float)
    size = row.pixel_size if modern else 10.0
    grid = PixelGrid(row.x0, row.y0, image.shape, size)
    if size > 10 or (size == 10 and any(abs(v - 10 * round(v / 10)) > 1e-6 for v in (row.x0, row.y0))):
        raise ValueError(f"Patch for {row.item_id}/{row.tank_id} must use the M1 grid at 10 m or a finer grid.")
    if modern:
        mask = np.stack(row.scl_clear_mask)
        if mask.shape != image.shape or not np.isin(mask, (0, 1)).all():
            raise ValueError(f"Invalid binary SCL mask for {row.item_id}/{row.tank_id}.")
        image[mask == 0] = np.nan
    return image, grid


def shadow_geometry(row) -> tuple[Cylinder, float]:
    tank = Cylinder(row.center_x, row.center_y, row.radius_m, row.sim_height_m)
    return tank, row.solar_azimuth_deg - row.convergence_deg


def optical_features(obs: pd.DataFrame, tanks: pd.DataFrame, patches: pd.DataFrame | None = None) -> pd.DataFrame:
    """Clear roof radiometry and optional SCL-masked 10 m brightness patches."""
    frame = _observations(obs, tanks, S2_COLUMNS)
    clear = frame.valid_pixel_frac.between(CLEAR_FRACTION, 1) & np.isfinite(frame.brightness_mean)
    frame = _unique_passes(frame.loc[clear]).join(tanks, on="tank_id")
    pad = frame.exterior_brightness_median
    frame["pad_brightness_ratio"] = frame.brightness_mean / pad.where(
        np.isfinite(pad) & (pad > 0) & (frame.exterior_valid_pixel_count > 0))
    elev = frame.solar_elevation_deg.where(frame.solar_elevation_deg.between(0, 90, inclusive="right"))
    frame["solar_elevation_deg"] = elev
    # Shadow length scales as headroom * cot(elevation). Undo this and
    # scale by radius/height so the directional darkening is dimensionless.
    frame["darkening_index"] = ((1 - frame.pad_brightness_ratio) * np.tan(np.deg2rad(elev.where(elev < 90)))
                                * frame.radius_m / frame.sim_height_m)
    grid_azimuth = frame.solar_azimuth_deg.where(np.isfinite(frame.solar_azimuth_deg)) - frame.convergence_deg
    frame["darkening_east"] = frame.darkening_index * np.sin(np.deg2rad(grid_azimuth))
    frame["darkening_north"] = frame.darkening_index * np.cos(np.deg2rad(grid_azimuth))
    frame[SIM] = np.nan
    frame["patch_supplied"] = False
    if patches is not None:
        modern = "visible_brightness" in patches
        brightness_column = "visible_brightness" if modern else "brightness"
        values = ["scl_clear_mask", "pixel_size", "date_utc"] if modern else []
        patch_table = patches[["item_id", "tank_id", "x0", "y0", brightness_column, *values]]
        patch_table = patch_table.rename(columns={"date_utc": "patch_date_utc"}).set_index(["item_id", "tank_id"])
        if not patch_table.index.is_unique:
            raise ValueError("Duplicate item_id/tank_id in the patch table.")
        frame = frame.join(patch_table, on=["item_id", "tank_id"])
        frame["patch_supplied"] = frame[brightness_column].notna()
        if "patch_date_utc" in frame:
            joined = frame.loc[frame.patch_supplied]
            if not pd.to_datetime(joined.patch_date_utc, utc=True).eq(joined[TIME].dt.normalize()).all():
                raise ValueError("Patch date_utc disagrees with observation acquisition time.")
        usable = frame.patch_supplied & elev.notna() & grid_azimuth.notna()
        with progress("Matching clear roof patches", total=int(usable.sum()), unit="patch", mininterval=0.2) as bar:
            for row in frame.loc[usable].itertuples():
                image, grid = patch_image_grid(row)
                tank, grid_azimuth_deg = shadow_geometry(row)
                fit = match_shadow(image, tank, grid, grid_azimuth_deg, row.solar_elevation_deg)
                frame.loc[row.Index, SIM] = [fit.sim_fill_frac, fit.sim_r2, fit.sim_rmse]
                bar.update()
    return frame[["tank_id", "item_id", TIME, KNOWN, "height_imputed", "patch_supplied", *OPTICAL]]


def sar_features(obs: pd.DataFrame, tanks: pd.DataFrame) -> pd.DataFrame:
    """Per-tank, per-direction, per-track SAR metrics relative to earlier passes."""
    frame = _observations(obs, tanks, S1_COLUMNS)
    if not frame.orbit_state.isin(ORBITS).all() or not frame.relative_orbit.between(1, 175).fillna(False).all():
        raise ValueError("Valid S1 observations require orbit direction and relative orbit.")
    frame = _unique_passes(frame, ["orbit_state", "relative_orbit"]).reset_index(drop=True)
    for pol in ("vv", "vh"):
        frame[f"{pol}_db"] = frame[f"{pol}_db_mean"]
        frame[f"rim_minus_interior_{pol}_db"] = (
            frame[f"rim_{pol}_db_mean"] - frame[f"{pol}_db_mean"]).where(frame.rim_valid_pixel_count > 0)
    frame[SAR] = frame[SAR].replace([np.inf, -np.inf], np.nan)
    frame = frame.loc[frame.vv_db.notna() & frame.vh_db.notna()].copy()
    anomalies = [f"{name}_anomaly" for name in SAR]
    zscores = [f"{name}_z" for name in SAR]
    frame[anomalies + zscores] = np.nan
    groups = frame.groupby(["tank_id", "orbit_state", "relative_orbit"], sort=False)
    with progress("Referencing SAR histories", total=groups.ngroups, unit="track", mininterval=0.2) as bar:
        for _, group in groups:
            ordered = group.sort_values(KNOWN)
            # Prefix ends strictly before this acquisition, even for products
            # that only became available after a newer pass was acquired.
            end = ordered[KNOWN].searchsorted(ordered[TIME], side="left")
            values = ordered[SAR].to_numpy(dtype=float)
            finite = np.isfinite(values)
            observed = np.where(finite, values, 0)

            def prefix(data):
                return np.vstack((np.zeros(len(SAR)), np.cumsum(data, axis=0)))[end]

            counts, sums, squares = prefix(finite), prefix(observed), prefix(observed**2)
            means = sums / np.where(counts > 0, counts, np.nan)
            variance = (squares - sums * means) / np.where(counts > 1, counts - 1, np.nan)
            delta = values - means
            frame.loc[ordered.index, anomalies] = delta
            frame.loc[ordered.index, zscores] = delta / np.sqrt(np.where(variance > 1e-12, variance, np.nan))
            bar.update()
    return frame[["tank_id", "item_id", TIME, KNOWN, "orbit_state", "relative_orbit", *SAR_FEATURES]]


def _window(frame, cutoff, days):
    start, stop = frame.index.searchsorted([cutoff - pd.Timedelta(days=days), cutoff])
    rows = frame.iloc[start:stop]
    return rows.loc[rows[KNOWN] < cutoff]


def _weighted(tank_means, weights):
    """A separate denominator for each signal's observed tanks."""
    w = weights.reindex(tank_means.index)
    numer = tank_means.mul(w, axis=0).sum()
    denom = tank_means.notna().mul(w, axis=0).sum()
    return numer / denom.where(denom > 0)


S1_SCENE_COUNT = "s1_scene_count_14d"
S1_RADAR_GAP = "s1_radar_gap_14d"


def radar_scene_counts(matrix: pd.DataFrame) -> pd.Series:
    """Read the combined count or derive it from a legacy per-orbit matrix."""
    if S1_SCENE_COUNT in matrix:
        counts = matrix[S1_SCENE_COUNT]
    else:
        columns = [f"s1_{orbit}_pass_count_14d" for orbit in ORBITS]
        counts = matrix.reindex(columns=columns).sum(axis=1, min_count=len(columns))
    invalid = counts.notna() & (~np.isfinite(counts) | counts.lt(0) | counts.mod(1).ne(0))
    if invalid.any():
        raise ValueError("Sentinel-1 scene counts must be nonnegative integers or missing.")
    return counts.astype("Int64")


def radar_window_features(by_orbit, cutoff, days, weights, total) -> dict:
    record = {}
    for orbit, history in by_orbit.items():
        passes = _window(history, cutoff, days)
        means = passes.groupby("tank_id")[SAR_FEATURES].mean()
        prefix, suffix = f"s1_{orbit}_", f"_{days}d"
        record[prefix + "pass_count" + suffix] = len(passes.reset_index()[[TIME, "relative_orbit"]].drop_duplicates())
        record[prefix + "capacity_frac" + suffix] = weights.reindex(means.index).sum() / total
        record.update({prefix + key + suffix: val for key, val in _weighted(means, weights).items()})
    return record


def radar_histories(radar):
    return {orbit: radar.loc[radar.orbit_state.eq(orbit)].set_index(TIME).sort_index() for orbit in ORBITS}


def weekly_features(eia: pd.DataFrame, tanks: pd.DataFrame, optical: pd.DataFrame,
                    radar: pd.DataFrame) -> pd.DataFrame:
    """Preserve every EIA Friday. Its stock and change columns are targets."""
    dates = pd.to_datetime(eia[WEEK], utc=True)
    if (dates.empty or dates.isna().any() or dates.duplicated().any()
            or not (dates.dt.day_of_week == 4).all() or not dates.eq(dates.dt.normalize()).all()):
        raise ValueError("EIA requires one date per Friday at midnight.")
    weights = tanks.weight_bbl
    total = weights.sum()
    clear_by_known = optical.sort_values(KNOWN)
    last_clear = pd.Series(pd.NaT, index=tanks.index, dtype="datetime64[ns, UTC]")
    cursor = 0
    s2 = optical.set_index(TIME).sort_index()
    by_orbit = radar_histories(radar)
    records = []
    with progress("Aggregating UTC Fridays", total=len(dates), unit="week", mininterval=0.2) as bar:
        for friday in dates.sort_values():
            cutoff = friday + pd.Timedelta(days=1)
            record = {WEEK: friday}
            end = clear_by_known[KNOWN].searchsorted(cutoff)
            new = clear_by_known.iloc[cursor:end].groupby("tank_id")[TIME].max()
            previous = last_clear.reindex(new.index)
            newer = new.loc[previous.isna() | (new > previous)]
            last_clear.loc[newer.index] = newer
            cursor = end
            age = (friday - last_clear.dt.normalize()).dt.days.dropna()
            record["s2_days_since_clear_pass"] = np.average(age, weights=weights.loc[age.index]) if len(age) else np.nan
            record["s2_clear_age_known_capacity_frac"] = weights.loc[age.index].sum() / total
            for days in WINDOWS:
                suffix = f"_{days}d"
                clear = _window(s2, cutoff, days)
                means = clear.groupby("tank_id")[OPTICAL].mean()
                record["s2_clear_capacity_frac" + suffix] = weights.reindex(means.index).sum() / total
                fitted = means.index[means.sim_fill_frac.notna()]
                record["s2_sim_capacity_frac" + suffix] = weights.reindex(fitted).sum() / total
                record.update({f"s2_{key}{suffix}": value for key, value in _weighted(means, weights).items()})
                record.update(radar_window_features(by_orbit, cutoff, days, weights, total))
            records.append(record)
            bar.update()
    summary = pd.DataFrame.from_records(records)
    summary[WEEK] = summary[WEEK].dt.tz_localize(None)
    summary[S1_SCENE_COUNT] = radar_scene_counts(summary)
    summary[S1_RADAR_GAP] = summary[S1_SCENE_COUNT].eq(0)
    return eia.assign(**{WEEK: dates.dt.tz_localize(None)}).merge(summary, on=WEEK, validate="one_to_one", how="left")


def _read_sensor(path, required):
    schema = pq.read_schema(path)
    optional = [key for key in ("date_utc", "first_available_utc") if key in schema.names]
    return pd.read_parquet(path, columns=[*required, *optional])


LIVE_MATRIX = "data/processed/weekly_live_feature_matrix.parquet"
LIVE_FEATURE_RECEIPT = "reports/s2_m4_live_feature_receipt.json"


def build_matrix(root: Path, registry_path: Path, patch_path: Path | None = None,
                 *, through_friday: date | None = None, scalar_only: bool = False) -> dict:
    if patch_path is None and not scalar_only and (root / S2_PATCH_FILE).is_file():
        patch_path = root / S2_PATCH_FILE
    processed = root / "data/processed"
    output = processed / "weekly_feature_matrix.parquet"
    receipt_path = root / "reports/s2_m2_feature_receipt.json"
    if through_friday is not None:
        if through_friday.weekday() != 4:
            raise ValueError("--through-friday must identify a Friday.")
        output, receipt_path = root / LIVE_MATRIX, root / LIVE_FEATURE_RECEIPT
    with progress("Loading M2 inputs", total=4 + int(patch_path is not None), unit="file") as bar:
        tanks = prepare_tanks(load_registry(registry_path))
        bar.update()
        eia = pd.read_parquet(processed / "eia_cushing_weekly.parquet")
        if through_friday is not None:
            eia[WEEK] = pd.to_datetime(eia[WEEK], utc=True).dt.tz_localize(None)
            calendar = pd.date_range(eia[WEEK].min(), through_friday, freq="W-FRI", name=WEEK)
            if calendar.empty:
                raise ValueError("--through-friday predates the available EIA history.")
            eia = eia.set_index(WEEK).reindex(calendar).reset_index()
        bar.update()
        s2 = _read_sensor(root / S2_OBSERVATIONS, S2_COLUMNS)
        bar.update()
        s1 = _read_sensor(processed / "s1_tank_observations.parquet", S1_COLUMNS)
        bar.update()
        patches = None
        if patch_path is not None:
            patches = read_patches(patch_path)
            bar.update()
    optical = optical_features(s2, tanks, patches)
    radar = sar_features(s1, tanks)
    matrix = weekly_features(eia, tanks, optical, radar)
    content = matrix.to_parquet(index=False)
    receipt = {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "parquet": output.relative_to(root).as_posix(),
        "parquet_sha256": hashlib.sha256(content).hexdigest(), "weeks": len(matrix),
        "first_friday": str(matrix[WEEK].min().date()), "last_friday": str(matrix[WEEK].max().date()),
        "cutoff": "Saturday 00:00 UTC exclusive", "window_days": list(WINDOWS),
        "time_basis": {name: "acquisition and first availability" if "first_available_utc" in obs else
                       "retrospective acquisition only" for name, obs in (("s1", s1), ("s2", s2))},
        "target_columns": [col for col in eia if col != WEEK],
        "registry": str(registry_path), "floating_roofs": len(tanks),
        "weight_bbl": float(tanks.weight_bbl.sum()), "median_rim_height_m": float(tanks.rim_height_m.median()),
        "height_imputed_tank_ids": tanks.index[tanks.height_imputed].tolist(),
        "capacity_imputed_tank_ids": tanks.index[tanks.capacity_imputed].tolist(),
        "s2_clear_min_valid_fraction": CLEAR_FRACTION, "s2_input_rows": len(s2), "s1_input_rows": len(s1),
        "s2_clear_tank_passes": len(optical), "s2_patch_file": str(patch_path) if patch_path else None,
        "s2_clear_with_patch": int(optical.patch_supplied.sum()), "s2_successful_fits": int(optical.sim_fill_frac.count()),
        "s2_clear_scalar_only": int((~optical.patch_supplied).sum()),
        "s1_valid_tank_passes": {orbit: int(radar.orbit_state.eq(orbit).sum()) for orbit in ORBITS},
        "s1_radar_gap_weeks_14d": int(matrix[S1_RADAR_GAP].sum()),
    }
    with progress("Publishing M2 outputs", total=2, unit="file") as bar, project_lock(root):
        previous = output.read_bytes() if output.exists() else None
        write_bytes(output, content)
        bar.update()
        try:
            write_json(receipt_path, receipt)
        except OSError:
            if previous is None:
                output.unlink()
            else:
                write_bytes(output, previous)
            raise
        bar.update()
    return receipt


def main(argv=None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY)
    patch_args = parser.add_mutually_exclusive_group()
    patch_args.add_argument("--s2-patch-file", "--patches", type=Path,
                            help=f"Clear brightness patch Parquet (default when present: {S2_PATCH_FILE}).")
    patch_args.add_argument("--scalar-only", action="store_true", help="Skip the default patch file.")
    parser.add_argument("--through-friday", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="Write a separate live matrix through this Friday, including unpublished EIA weeks.")
    args = parser.parse_args(argv)
    try:
        with project_lock(root, name="m2-features", blocking=False):
            receipt = build_matrix(root, args.registry_path, args.s2_patch_file,
                                   through_friday=args.through_friday, scalar_only=args.scalar_only)
            if args.through_friday is None:
                finish_run(root, "S2-M2", completed=("tank_features", "weekly_features"))
    except (OSError, KeyError, ValueError) as exc:
        print(f"M2 feature build failed: {exc}", file=sys.stderr)
        return 1
    print(f"Published {receipt['weeks']} Fridays to {root / receipt['parquet']}")
    print(root / "reports/s2_m2_feature_receipt.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
