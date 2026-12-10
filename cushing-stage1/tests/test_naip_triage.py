"""Synthetic RGB+NIR windows and tank shapes for conservative NAIP refinement."""
from contextlib import contextmanager
import math

import geopandas as gpd
import numpy as np
import pytest
from rasterio.features import geometry_mask
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box

from cushing.stage1 import naip_triage as nt
from cushing.stage1.review import CRS

SHAPE = (256, 256)
TRANSFORM = from_origin(0, 76.8, 0.3, 0.3)


@contextmanager
def raster(patches, *, invalid=None):
    signal = np.empty((4, *SHAPE), dtype=np.uint8)
    signal[:] = np.array([28, 30, 31, 27])[:, None, None]
    for geom, values in patches:
        inside = geometry_mask([geom], SHAPE, TRANSFORM, invert=True)
        signal[:, inside] = np.array(values)[:, None]
    with MemoryFile() as memory:
        with memory.open(driver="GTiff", count=4, height=SHAPE[0], width=SHAPE[1],
                         dtype="uint8", transform=TRANSFORM, crs=CRS, photometric="RGB",
                         alpha="UNSPECIFIED") as writer:
            writer.write(signal)
            writer.colorinterp = nt.BANDS
            if invalid is not None:
                valid = geometry_mask([invalid], SHAPE, TRANSFORM)
                writer.write_mask(valid)
        with memory.open() as src:
            yield src


def row(tank_id, geom, osm_id=None, **fields):
    return {"tank_id": tank_id, "geometry": geom, "review_status": "pending", "roof_type": None,
            "osm_ids": f'["{osm_id}"]' if osm_id else "[]", "triage_osm_id": osm_id,
            "area_m2": geom.area, "circularity": 4 * math.pi * geom.area / geom.length**2,
            "triage_reason": "osm_shell_candidate" if osm_id else "unmapped_candidate",
            "notes": None, "edge_clipped": 0, **fields}


def features(records):
    return gpd.GeoDataFrame(records, geometry="geometry", crs=CRS)


@pytest.fixture
def shadow_tank():
    origin = Point(38, 38)
    rim = origin.buffer(14, quad_segs=64)
    osm = origin.buffer(12.5)
    angles = np.deg2rad(np.arange(0, 360, 3))
    west = abs(angles - np.pi)
    radius = 14 + 10 * np.clip(np.cos(np.minimum(west / np.deg2rad(42), 1) * np.pi / 2), 0, 1)
    polygon = Polygon(np.column_stack((origin.x + radius * np.cos(angles),
                                       origin.y + radius * np.sin(angles))))
    return polygon, rim, osm


def test_ransac_refits_shadow_and_preserves_ids_and_pending(shadow_tank):
    bloated, rim, osm = shadow_tank
    rows = features([row("CUSH-SAM-example", bloated, "way/1", notes="Existing")])
    mapped = features([{"osm_id": "way/1", "geometry": osm}])
    with raster([(rim, (163, 165, 169, 157))]) as src:
        new, summary = nt.refine_pending(rows, mapped, src)
    result = new.iloc[0]
    assert summary["osm_circle_refit"] == summary["pending_osm"] == 1
    assert result["triage_reason"] == nt.REFIT and "Existing | auto_shadow_circle_refit" in result.notes
    assert len(result.geometry.exterior.coords) == 65
    assert result.geometry.centroid.distance(rim.centroid) < 0.15
    assert result.area_m2 == pytest.approx(rim.area, rel=0.02)
    assert result.circularity >= 0.95 and result.geometry.covers(osm)
    assert result.tank_id == "CUSH-SAM-example" and result.osm_ids == '["way/1"]'
    assert result.review_status == "pending" and result.roof_type is None
    assert rows.iloc[0].geometry.equals(bloated)


@pytest.mark.parametrize("scenario", ["bright_trim", "dark_roof", "inner_roof", "nodata", "wrong_osm", "clipped"])
def test_ambiguous_osm_polygons_remain_pending_and_unchanged(shadow_tank, scenario):
    bloated, rim, osm = shadow_tank
    patches = [(rim, (165, 167, 170, 155))]
    invalid = None
    clipped = 0
    if scenario == "bright_trim":
        patches = [(bloated, (165, 167, 170, 155))]
    elif scenario == "dark_roof":
        patches = [(rim, (72, 74, 75, 70))]
    elif scenario == "inner_roof":
        patches = [(rim.buffer(-3), (168, 169, 172, 161))]
    elif scenario == "nodata":
        invalid = box(0, 0, 36, 76)
    elif scenario == "wrong_osm":
        osm = Point(45, 38).buffer(12.5)
    else:
        clipped = 1
    rows = features([row("tank", bloated, "way/1", edge_clipped=clipped)])
    mapped = features([{"osm_id": "way/1", "geometry": osm}])
    with raster(patches, invalid=invalid) as src:
        new, summary = nt.refine_pending(rows, mapped, src)
    assert summary["osm_refit_candidates"] == 1 and summary["osm_circle_refit"] == 0
    assert sum(summary["guard_counts"].values()) == 1
    assert new.iloc[0].geometry.equals(bloated) and new.iloc[0].review_status == "pending"


def test_rounded_buildings_trees_and_ponds_only_reject_unmapped():
    square = box(12, 12, 24, 24).buffer(5)
    crown = Point(57, 17).buffer(11)
    pond = Point(17, 56).buffer(11)
    protected = Point(56, 55).buffer(11)
    records = [row("rounded_square", square), row("tree", crown), row("pond", pond),
               row("protected", protected, "way/1")]
    assert records[0]["circularity"] >= 0.80
    rows = features(records)
    mapped = features([{"osm_id": "way/1", "geometry": protected.buffer(-1)}])
    with raster([(square, (141, 144, 151, 135)), (crown, (41, 65, 42, 166)),
                 (pond, (33, 61, 59, 18)), (protected, (41, 65, 42, 166))]) as src:
        new, summary = nt.refine_pending(rows, mapped, src)
    new = new.set_index("tank_id")
    assert len(new) == len(rows) and new.roof_type.isna().all()
    assert new.triage_reason.to_dict() == {"rounded_square": nt.RECTANGULAR, "tree": nt.VEGETATION,
                                        "pond": nt.WATER, "protected": "osm_shell_candidate"}
    assert new.review_status.to_dict() == {"rounded_square": "rejected", "tree": "rejected",
                                          "pond": "rejected", "protected": "pending"}
    assert [summary[f"unmapped_rejected_{kind}"] for kind in ("shape", "ndvi", "ndwi")] == [1, 1, 1]
    assert summary["pending_osm"] == 1 and summary["pending_unmapped"] == 0


def test_dark_water_rule_leaves_neutral_dark_and_missing_data_pending():
    assert nt.spectral_screen(np.array([[29], [37], [37], [31]], dtype="float32"))[0] == nt.WATER
    assert nt.spectral_screen(np.full((4, 100), 30, dtype="float32"))[0] is None
    geom = Point(35, 35).buffer(13)
    rows = features([row("unknown", geom)])
    mapped = features([{"osm_id": "way/1", "geometry": geom}]).iloc[:0]
    with raster([(geom, (32, 84, 60, 181))], invalid=geom) as src:
        new, summary = nt.refine_pending(rows, mapped, src)
    assert summary["pending_unmapped"] == 1 and summary["unmapped_rejected_ndvi"] == 0
    assert summary["guard_counts"]["unmapped_insufficient_valid_naip"] == 1
    assert new.iloc[0].review_status == "pending"
