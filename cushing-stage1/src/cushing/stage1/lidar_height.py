"""Bounded 3DEP EPT reads and pad-referenced tank shell measurements."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import ceil, floor, pi
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from zipfile import BadZipFile

import numpy as np
import shapely
from numpy.lib.recfunctions import repack_fields
from pyproj import CRS, Transformer
from scipy.optimize import least_squares

from .circle_fit import METRIC_CRS, CircleFit
from .common import ROOT, config, resource_path

DEFAULT_CACHE = ROOT / "data/interim/lidar/m4/ept-cache"
TILE_SIZE_M = 400
GROUND_OFFSET_M = (3.0, 10.0)
RIM_HALF_WIDTH_M = 1.0
MIN_GROUND_POINTS, MIN_GROUND_SECTORS = 30, 6
MIN_RIM_POINTS, MIN_RIM_SECTORS = 24, 8
MIN_COHERENT_RIM_SECTORS = 5
RIM_BAND_M = 2.0
SECTORS = 12
BARRELS_PER_M3 = 6.28981
FLOATING = "external_floating_roof"
CONSTRUCTION = "under_construction_or_empty_pad"
POINT_FIELDS = ("X", "Y", "Z", "Classification", "GpsTime")
FLAG_FIELDS = ("Withheld", "ClassFlags")
RETRY_DELAYS_S = (2, 4, 8)
EPT_TRANSPORT_ERRORS = (
    "could not read from", "couldn't read from", "failed to fetch", "http", "curl",
    "timed out", "timeout", "connection", "could not resolve", "network", "arbiter",
)


class EptReadError(RuntimeError):
    """An EPT transport failure prevented reading a query window."""


@dataclass(frozen=True)
class ShellMeasurement:
    ground_elev_m: float | None = None
    rim_elev_m: float | None = None
    interior_roof_elev_m: float | None = None
    rim_height_m: float | None = None
    shell_capacity_bbl: float | None = None
    ground_pts: int = 0
    rim_pts: int = 0
    interior_pts: int = 0
    ground_sectors: int = 0
    rim_sectors: int = 0
    ground_slope: float | None = None
    ground_residual_iqr_m: float | None = None
    rim_sector_iqr_m: float | None = None
    height_sensitivity_m: float | None = None
    lidar_acquisition_start: str | None = None
    lidar_acquisition_end: str | None = None
    qa_flags: tuple[str, ...] = ()


def tank_bounds(circle: CircleFit) -> tuple[float, float, float, float]:
    reach = circle.radius_m + GROUND_OFFSET_M[1]
    return (circle.center_x - reach, circle.center_y - reach,
            circle.center_x + reach, circle.center_y + reach)


class EptSource:
    """Reuse the M1 source and keep an atomic, query-keyed point cache."""

    def __init__(self, cache_dir: Path, *, cache_only=False):
        self.cache_dir = cache_dir
        self.cache_only = cache_only
        self.project = config()["lidar_project"]
        projects = json.loads(resource_path("manifests/ept-projects.geojson").read_text(encoding="utf-8"))
        self.url = next(item["properties"]["url"] for item in projects["features"]
                        if item["properties"]["name"] == self.project)
        if not self.url.startswith("https://s3-us-west-2.amazonaws.com/usgs-lidar-public/"):
            raise ValueError("Expected the M1 public USGS EPT endpoint.")
        vertical_path = resource_path("manifests/ept/vertical-reference.json")
        self.vertical_path = vertical_path.relative_to(ROOT)
        vertical_text = vertical_path.read_text(encoding="utf-8")
        self.vertical = json.loads(vertical_text)
        self.vertical_digest = hashlib.sha256(vertical_text.encode()).hexdigest()
        header_path = resource_path(f"manifests/ept/{self.project}.json")
        header = json.loads(header_path.read_text(encoding="utf-8"))
        source = CRS.from_wkt(header["srs"]["wkt"])
        target = CRS.from_user_input(METRIC_CRS)
        checks = self.vertical["source_checks"]
        if (self.vertical["project"] != self.project or source.to_epsg() != 3857
                or self.vertical["ept_horizontal_epsg"] != source.to_epsg()
                or not all(axis.unit_conversion_factor == 1 for axis in (*source.axis_info, *target.axis_info))
                or self.vertical["ept_z_unit"] != "metre"
                or self.vertical["source_vertical_datum"] != "NAVD88 / GEOID18"
                or len(checks) < 3
                or any(check["source_z_units"] != "US survey foot" or not np.allclose(
                    np.asarray(check["source_z_range"]) * (1200 / 3937), check["ept_z_range"],
                    atol=1e-6, rtol=0) for check in checks)):
            raise ValueError("EPT CRS or vertical units do not match the verified M1 source.")
        self.to_source = Transformer.from_crs(target, source, always_xy=True)

    def provenance(self):
        return {
            "lidar_project": self.project,
            "lidar_ept_url": self.url,
            "lidar_xy_crs": METRIC_CRS,
            "lidar_z_unit": self.vertical["ept_z_unit"],
            "lidar_z_datum": self.vertical["ept_vertical_datum"],
            "lidar_vertical_reference": self.vertical_path.as_posix(),
            "lidar_vertical_reference_sha256": self.vertical_digest,
            "lidar_survey_start": self.vertical["survey_start"],
            "lidar_survey_end": self.vertical["survey_end"],
        }

    def _query(self, bounds):
        # Snap outward to share identical windows across similar M2A and M3 fits.
        left, bottom, right, top = bounds
        snapped = (floor(left / 16) * 16, floor(bottom / 16) * 16,
                   ceil(right / 16) * 16, ceil(top / 16) * 16)
        x0, y0, x1, y1 = self.to_source.transform_bounds(*snapped, densify_pts=21)
        if not np.isfinite([x0, y0, x1, y1]).all():
            raise ValueError("Non-finite bounds for EPT query.")
        spec = [
            {"type": "readers.ept", "filename": self.url,
             "bounds": f"([{x0},{x1}],[{y0},{y1}])", "threads": 2},
            {"type": "filters.ferry", "dimensions": "Z=>EptZ"},
            {"type": "filters.reprojection", "out_srs": METRIC_CRS},
        ]
        pipeline_json = json.dumps(spec, sort_keys=True)
        cache_key = hashlib.sha256(f"{pipeline_json}\n{self.vertical_digest}".encode()).hexdigest()
        return pipeline_json, self.cache_dir / f"{cache_key}.npz"

    @staticmethod
    def _load_cache(target):
        try:
            with np.load(target, allow_pickle=False) as cached:
                points = cached["points"]
                if points.ndim == 1 and points.dtype.names in (
                    (*POINT_FIELDS, "Withheld"), (*POINT_FIELDS, "ClassFlags"),
                ):
                    return points
        except (OSError, ValueError, KeyError, BadZipFile):
            pass
        return None

    def cached(self, bounds):
        """Read an existing query window without contacting EPT."""
        _, target = self._query(bounds)
        return self._load_cache(target)

    def read(self, bounds: tuple[float, float, float, float]):
        pipeline_json, target = self._query(bounds)
        cached = self._load_cache(target)
        if cached is not None:
            return cached
        if self.cache_only:
            raise EptReadError(f"Missing or unreadable cached EPT window: {target}")

        import pdal

        for attempt in range(len(RETRY_DELAYS_S) + 1):
            try:
                pipeline = pdal.Pipeline(pipeline_json)
                pipeline.execute()
                break
            except (RuntimeError, OSError) as exc:
                message = str(exc).lower().replace("https://", "").replace("http://", "")
                # Match transport failures from the EPT reader and its HTTP backend.
                if not any(token in message for token in EPT_TRANSPORT_ERRORS):
                    raise
                permanent = re.search(r"(?:http(?:/\d(?:\.\d)?)?|status(?: code)?)\s*[:=]?\s*(400|401|403|404|410)\b",
                                      message)
                if permanent or attempt == len(RETRY_DELAYS_S):
                    raise EptReadError(str(exc)) from exc
                sleep(RETRY_DELAYS_S[attempt])
        # Read each stage's CRS. Python PDAL's srswkt2 describes the source table.
        metadata = pipeline.metadata["metadata"]
        ept_srs = metadata["readers.ept"]["spatialreference"]
        utm_srs = metadata["filters.reprojection"]["spatialreference"]
        if CRS.from_user_input(ept_srs).to_epsg() != 3857:
            raise RuntimeError("PDAL's EPT source CRS differs from the verified M1 header.")
        if CRS.from_user_input(utm_srs).to_epsg() != 32614:
            raise RuntimeError("PDAL did not return UTM zone 14N points.")
        arrays = pipeline.arrays
        if arrays:
            points = arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
            dimensions = points.dtype.names or ()
            # PDAL can expose the LAS withheld bit separately from the EPT ClassFlags byte.
            flags = next((field for field in FLAG_FIELDS if field in dimensions), None)
            if flags is None or not set((*POINT_FIELDS, "EptZ")).issubset(dimensions):
                raise RuntimeError(f"PDAL returned unexpected EPT dimensions: {dimensions}")
            if not np.array_equal(points["Z"], points["EptZ"]):
                raise RuntimeError("PDAL changed the verified EPT elevations during reprojection.")
            # Compact the structured array so the cached copy omits unused dimensions.
            points = repack_fields(points[[*POINT_FIELDS, flags]])
        else:
            points = np.empty(0, dtype=[("X", "f8"), ("Y", "f8"), ("Z", "f8"),
                                        ("Classification", "u1"), ("GpsTime", "f8"), ("Withheld", "u1")])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.cache_dir, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, points=points)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return points


def _iqr(values) -> float:
    return float(np.diff(np.percentile(values, [25, 75]))[0])


def _sector_groups(mask, sectors, minimum):
    groups = [np.flatnonzero(mask & (sectors == sector)) for sector in range(SECTORS)]
    return [group for group in groups if len(group) >= minimum]


def _coherent_rim_band(groups, levels, sectors, z, ground, interior, roof_type):
    """Find the highest corroborated band when sector highs disagree."""
    heights = levels[:, 1]
    sector_ids = np.array([sectors[group[0]] for group in groups])
    # A recovered rim must be distinguishable from the pad and a floating deck.
    min_rim = ground + 2 if ground is not None else -np.inf
    if roof_type == FLOATING and interior is not None:
        min_rim = max(min_rim, interior + 0.5)
    for upper in np.sort(heights)[::-1]:
        lower = max(upper - RIM_BAND_M, min_rim)
        selected = np.flatnonzero((heights >= lower) & (heights <= upper))
        if len(selected) < MIN_COHERENT_RIM_SECTORS:
            continue
        highest_returns = [np.count_nonzero((z[groups[i]] >= lower) &
                                           (z[groups[i]] <= upper + 0.5)) for i in selected]
        selected = selected[np.asarray(highest_returns) >= 2]
        if len(selected) < MIN_COHERENT_RIM_SECTORS:
            continue
        angles = sector_ids[selected]
        if np.diff(np.r_[angles, angles[0] + SECTORS]).max() <= SECTORS // 2:
            return selected
    return None


def _search_wall(mask, radial, sectors, z, ground, deck_ceiling, roof_type):
    """Search a ±2.5 m annulus for repeated elevations around the circumference."""
    eligible = mask & (np.abs(radial) <= 2.5) & (z > ground + 2)
    if roof_type == FLOATING:
        if deck_ceiling is None:
            return None
        eligible &= z > deck_ceiling
    groups = _sector_groups(eligible, sectors, minimum=2)
    if roof_type == "fixed_or_domed_roof":
        # Follow each sector's outer elevated edge to avoid measuring the dome upslope.
        groups = [g[radial[g] >= np.percentile(radial[g], 90) - 0.5] for g in groups]
        groups = [g for g in groups if len(g) >= 2]
    if len(groups) < MIN_COHERENT_RIM_SECTORS:
        return None

    # Sector percentiles propose levels. Actual neighboring returns must support
    # each level independently, including when a railing spoils a sector's p95.
    proposals = np.unique([np.percentile(z[g], [75, 90, 95]) for g in groups])
    for level in proposals[::-1]:
        supports = [g[np.abs(z[g] - level) <= 0.65] for g in groups]
        supports = [g for g in supports if len(g) >= 2]
        if len(supports) < MIN_COHERENT_RIM_SECTORS or sum(map(len, supports)) < MIN_RIM_POINTS:
            continue
        angles = [sectors[g[0]] for g in supports]
        if np.diff([*angles, angles[0] + SECTORS]).max() <= SECTORS // 2:
            return supports
    return None


def _ground_plane(groups, x, y, z):
    # Low percentiles within balanced sectors reduce the influence of berm returns.
    levels = np.array([np.percentile(z[group], [25, 35, 50]) for group in groups])
    design = np.array([[np.median(x[group]), np.median(y[group]), 1] for group in groups])
    lower = levels[:, 1]
    fit = least_squares(lambda plane: design @ plane - lower, [0, 0, np.median(lower)],
                        loss="huber", f_scale=0.3).x
    residual = lower - design @ fit
    deviation = np.abs(residual - np.median(residual))
    keep = deviation <= max(0.6, 3 * 1.4826 * np.median(deviation))
    support = [group for group, good in zip(groups, keep) if good]
    if len(support) < MIN_GROUND_SECTORS or sum(map(len, support)) < MIN_GROUND_POINTS:
        return support, None
    (sx, sy, elevation), _, rank, _ = np.linalg.lstsq(design[keep], lower[keep], rcond=None)
    if rank != 3:
        return support, None
    residual_iqr = _iqr(lower[keep] - design[keep] @ [sx, sy, elevation])
    sensitivity = float(np.median(levels[keep, 2] - levels[keep, 0]))
    return support, (float(elevation), float(np.hypot(sx, sy)), residual_iqr, sensitivity)


def _acquisition_dates(points, mask):
    if "GpsTime" not in points.dtype.names:
        return None, None
    times = points["GpsTime"][mask]
    # M1 verified adjusted standard GPS time. GPS was 18 s ahead of UTC in 2022/23.
    times = times[np.isfinite(times) & (times > 0)]
    if not len(times):
        return None, None
    utc_epoch = datetime(1980, 1, 6, tzinfo=timezone.utc)
    try:
        return tuple((utc_epoch + timedelta(seconds=float(t) + 1e9 - 18)).date().isoformat()
                     for t in (times.min(), times.max()))
    except OverflowError:
        return None, None


def measure_shell(points: np.ndarray, circle: CircleFit, *, neighbors=None,
                  roof_type: str | None = None, naip_year: int | None = None,
                  survey_start: str = "2022-12-17", survey_end: str = "2023-01-26") -> ShellMeasurement:
    """Measure a local pad plane, rim and interior from UTM XY and NAVD88 Z meters."""
    r = circle.radius_m
    if r is None:
        raise ValueError("A circle fit is required for shell measurement.")
    classes = points["Classification"]
    x, y, z = points["X"] - circle.center_x, points["Y"] - circle.center_y, points["Z"]
    distance = np.hypot(x, y)
    usable = np.isfinite(distance) & np.isfinite(z) & ~np.isin(classes, [7, 18])
    if "Withheld" in points.dtype.names:
        usable &= points["Withheld"] == 0
    if "ClassFlags" in points.dtype.names:
        usable &= (points["ClassFlags"] & 4) == 0
    if neighbors is not None:
        usable &= ~shapely.intersects_xy(neighbors, points["X"], points["Y"])
    sectors = (((np.arctan2(y, x) % (2 * pi)) / (2 * pi)) * SECTORS)
    sectors = np.where(np.isfinite(sectors), sectors, -1).astype(int) % SECTORS

    ground_mask = (usable & (classes == 2) & (distance >= r + GROUND_OFFSET_M[0])
                   & (distance <= r + GROUND_OFFSET_M[1]))
    rim_distance = np.abs(distance - r)
    rim_mask = usable & (classes != 2) & (rim_distance <= RIM_HALF_WIDTH_M)
    # Leave a gap between the roof diagnostic and the wall/eave sample.
    interior_mask = usable & (classes != 2) & (distance < min(0.7 * r, r - RIM_HALF_WIDTH_M))
    ground_groups = _sector_groups(ground_mask, sectors, minimum=3)
    rim_groups = _sector_groups(rim_mask, sectors, minimum=2)
    flags = []
    ground = rim = interior = slope = ground_iqr = rim_iqr = sensitivity = None

    if len(ground_groups) >= MIN_GROUND_SECTORS and sum(map(len, ground_groups)) >= MIN_GROUND_POINTS:
        original_ground_sectors = len(ground_groups)
        ground_groups, plane = _ground_plane(ground_groups, x, y, z)
        if len(ground_groups) < original_ground_sectors:
            flags.append("ground_sectors_rejected")
        if plane is not None:
            ground, slope, ground_iqr, ground_sensitivity = plane
            if slope > 0.10:
                flags.append("steep_ground_pad")
    if ground is None:
        flags.append("sparse_ground_support")

    interior_pts = int(interior_mask.sum())
    if interior_pts >= 5:
        interior = float(np.median(z[interior_mask]))

    if len(rim_groups) >= MIN_RIM_SECTORS and sum(map(len, rim_groups)) >= MIN_RIM_POINTS:
        levels = np.array([np.percentile(z[group], [90, 95, 98]) for group in rim_groups])
        rim_iqr = _iqr(levels[:, 1])
        recovered = False
        if rim_iqr > RIM_BAND_M:
            selected = _coherent_rim_band(rim_groups, levels, sectors, z, ground, interior, roof_type)
            if selected is None:
                flags.append("inconsistent_rim_sectors")
            else:
                levels = levels[selected]
                rim_groups = [rim_groups[i] for i in selected]
                rim_iqr = _iqr(levels[:, 1])
                recovered = True
                flags.append("rim_sectors_rejected")
                if len(selected) < MIN_RIM_SECTORS:
                    flags.append("partial_rim_support")

        p90, rim, p98 = map(float, np.median(levels, axis=0))
        if ground is not None:
            narrow_mask = rim_mask & (rim_distance <= 0.65)
            if recovered:
                narrow_mask &= np.isin(sectors, [sectors[group[0]] for group in rim_groups])
            narrow = _sector_groups(narrow_mask, sectors, minimum=2)
            min_narrow_sectors = MIN_COHERENT_RIM_SECTORS if recovered else MIN_RIM_SECTORS
            if len(narrow) >= min_narrow_sectors and sum(map(len, narrow)) >= MIN_RIM_POINTS:
                narrower_rim = np.median([np.percentile(z[group], 95) for group in narrow])
                sensitivity = float(max(p98, narrower_rim) - min(p90, narrower_rim)
                                    + ground_sensitivity)
                if sensitivity > 1:
                    flags.append("height_sensitive_to_sampling")
            else:
                flags.append("height_sensitivity_unavailable")
    else:
        flags.append("sparse_rim_support")

    # A deck or its slightly raised perimeter can be consistent in many sectors.
    # Require vertical separation before accepting a floating-roof wall estimate.
    deck_ceiling = None
    if interior is not None and roof_type == FLOATING:
        deck_ceiling = max(interior + 1.0, float(np.percentile(z[interior_mask], 90)) + 0.5)
    ambiguous_deck = rim is not None and deck_ceiling is not None and rim <= deck_ceiling
    low = rim is not None and ground is not None and rim - ground < 5
    if (ground is not None and roof_type != CONSTRUCTION
            and (rim is None or "inconsistent_rim_sectors" in flags or ambiguous_deck or low)):
        supports = _search_wall(usable & (classes != 2), distance - r, sectors, z,
                                ground, deck_ceiling, roof_type)
        if supports is not None:
            levels = [np.median(z[g]) for g in supports]
            rim = float(np.median(levels))
            rim_iqr = _iqr(levels)
            rim_groups = supports
            rim_mask = np.zeros_like(usable)
            rim_mask[np.concatenate(supports)] = True
            flags = [f for f in flags if f not in (
                "sparse_rim_support", "inconsistent_rim_sectors", "partial_rim_support",
                "rim_sectors_rejected", "height_sensitive_to_sampling", "height_sensitivity_unavailable")]
            flags.append("rim_search_widened")
            if len(supports) < MIN_RIM_SECTORS:
                flags.append("partial_rim_support")
            # Repeat the independent level search at a narrower width.
            narrower = _search_wall(usable & (classes != 2) & (rim_distance <= 1.5),
                                    distance - r, sectors, z, ground, deck_ceiling, roof_type)
            sensitivity = None
            if narrower is None:
                flags.append("height_sensitivity_unavailable")
            else:
                alternate = np.median([np.median(z[g]) for g in narrower])
                sensitivity = float(abs(alternate - rim) + ground_sensitivity)
                if sensitivity > 1:
                    flags.append("height_sensitive_to_sampling")
        elif low or ambiguous_deck:
            flags.append("unresolved_low_rim" if low else "unresolved_deck_vs_rim")
            rim = None

    if (rim is not None and ground is not None and rim - ground < 5 and roof_type != FLOATING
            and (interior is None or interior <= rim + 0.5)):
        # A low level surface alone cannot distinguish an empty foundation from a short shell.
        flags.append("unresolved_low_rim")
        rim = None
    if interior is None:
        flags.append("sparse_interior_support")
    elif rim is not None and roof_type == FLOATING and interior >= rim - 0.3:
        flags.append("floating_roof_near_or_above_rim")
    elif rim is not None and roof_type == "fixed_or_domed_roof" and interior < rim - 1:
        flags.append("fixed_roof_below_eave")

    acquisition_start, acquisition_end = _acquisition_dates(points, ground_mask | rim_mask | interior_mask)
    if acquisition_start is None:
        flags.append("lidar_point_date_missing")
    else:
        if acquisition_start < survey_start or acquisition_end > survey_end:
            flags.append("lidar_point_date_outside_survey")
        if naip_year is not None and any(int(date[:4]) != naip_year
                                         for date in (acquisition_start, acquisition_end)):
            flags.append("lidar_naip_year_mismatch")

    height = capacity = None
    if roof_type == CONSTRUCTION:
        flags.append("construction_or_empty_pad")
    elif ground is not None and rim is not None:
        candidate = rim - ground
        if candidate < 5 or candidate > 25:
            flags.append("implausible_rim_height")
        if candidate > 0 and "inconsistent_rim_sectors" not in flags:
            height = candidate
            capacity = pi * r**2 * height * BARRELS_PER_M3

    return ShellMeasurement(
        ground_elev_m=ground, rim_elev_m=rim, interior_roof_elev_m=interior,
        rim_height_m=height, shell_capacity_bbl=capacity,
        ground_pts=sum(map(len, ground_groups)), rim_pts=int(rim_mask.sum()),
        interior_pts=interior_pts, ground_sectors=len(ground_groups), rim_sectors=len(rim_groups),
        ground_slope=slope, ground_residual_iqr_m=ground_iqr, rim_sector_iqr_m=rim_iqr,
        height_sensitivity_m=sensitivity, lidar_acquisition_start=acquisition_start,
        lidar_acquisition_end=acquisition_end, qa_flags=tuple(flags),
    )
