"""Synthetic regression tests for triage, QGIS closeout, and spatial export."""
import json
import sys

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import yaml
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box

from cushing.stage1 import dataset_export as ds
from cushing.stage1.common import sha256
from cushing.stage1.review import CLASSES, CRS, MANUAL, SAM, finalize, triage, write_review


def frame(*records):
    return gpd.GeoDataFrame(list(records), geometry="geometry", crs=CRS)


def tank(tank_id, geom, **fields):
    return {"tank_id": tank_id, "geometry": geom, "roof_type": CLASSES[0], "review_status": "accepted",
            "source": SAM, "naip_year": 2023, "source_item_ids": '["2023-a"]', "reviewer": "Reviewer",
            "review_date": "2026-11-20", "area_m2": geom.area, "circularity": 0.95, "notes": "",
            "edge_clipped": 0, "sam_stability": 0.96, "osm_ids": "[]", **fields}


def test_triage_prefers_outer_shell_and_preserves_audit_and_source(tmp_path):
    point = Point(0, 0)
    mapped = frame({"osm_id": "way/1", "geometry": point.buffer(10)},
                   {"osm_id": "way/2", "geometry": Point(50, 0).buffer(10)})
    proposals = frame(
        tank("inner", point.buffer(9), osm_ids='["way/1"]'),
        tank("outer", point.buffer(11), osm_ids='["way/1"]'),
        tank("clipped", point.buffer(15), edge_clipped=1, osm_ids='["way/1"]', notes="Existing note"),
        tank("background-kept", Point(90, 0).buffer(10), area_m2=250, circularity=0.80, sam_stability=0.90),
        tank("clutter", Point(120, 0).buffer(10), circularity=0.799))
    rows, summary = triage(proposals, mapped, mapped.iloc[[1]])
    expected = rows.set_index("tank_id")
    assert set(rows.loc[rows.review_status.eq("pending"), "tank_id"]) == {"outer", "background-kept"}
    assert "Existing note" in expected.at["clipped", "notes"]
    assert "outer" in expected.at["inner", "notes"]
    assert summary["rows"] == 5 and summary["matched_osm_lost"] == 0
    assert summary["pending_osm"] == summary["pending_unmapped"] == summary["mapped_without_proposal"] == 1
    other, _ = triage(proposals.iloc[::-1], mapped.iloc[::-1], mapped.iloc[[1]])
    assert rows.equals(other)

    original, output = tmp_path / "original.gpkg", tmp_path / "review.gpkg"
    proposals.to_file(original, layer="tank_proposals")
    digest = sha256(original)
    write_review(rows, original, output)
    assert sha256(original) == digest
    written = gpd.read_file(output, layer="reviewed_tanks")
    assert len(written) == 5 and written.crs.to_epsg() == 32614
    with pytest.raises(FileExistsError):
        write_review(rows, original, output)


def test_shared_osm_links_keep_distinct_winners_or_fail():
    a, b = Point(0, 0).buffer(10), Point(20, 0).buffer(10)
    mapped = frame({"osm_id": "a", "geometry": a}, {"osm_id": "b", "geometry": b})
    proposals = frame(tank("shared", Point(10, 0).buffer(18), osm_ids='["a","b"]'),
                      tank("a", a, osm_ids='["a"]'))
    rows, _ = triage(proposals, mapped, mapped.iloc[:0])
    assert dict(zip(rows.tank_id, rows.triage_osm_id)) == {"a": "a", "shared": "b"}
    with pytest.raises(ValueError, match="retain one distinct"):
        triage(proposals.iloc[:1], mapped, mapped.iloc[:0])


def test_finalize_uses_edited_geometry_and_fills_only_missing_review_metadata():
    geom = box(0, 0, 10, 10)
    raw = frame(tank(None, geom, source=None, naip_year=None, reviewer=None, review_date=None),
                tank("already", box(10, 0, 20, 10), reviewer="Alice", review_date="2026-11-19"))
    raw.index = [11, 21]
    footprints = frame({"item_id": "b", "year": 2023, "geometry": box(6, 0, 22, 10)},
                       {"item_id": "a", "year": 2023, "geometry": box(0, 0, 6, 10)},
                       {"item_id": "newer", "year": 2025, "geometry": box(0, 0, 30, 10)})
    out, summary = finalize(raw, footprints, "Bob", "2026-11-20")
    assert summary["passed"]
    assert out.at[11, "tank_id"].startswith("CUSH-M-") and out.at[11, "source"] == MANUAL
    assert out.at[11, "naip_year"] == 2023 and out.at[11, "reviewer"] == "Bob"
    assert out.at[21, "reviewer"] == "Alice" and out.at[21, "review_date"] == "2026-11-19"
    assert out.at[11, "area_m2"] == 100 and out.at[11, "circularity"] == pytest.approx(np.pi / 4)
    assert json.loads(out.at[11, "source_item_ids"]) == ["a", "b"]
    assert json.loads(out.at[21, "source_item_ids"]) == ["b"]


def test_finalizer_reports_pending_duplicate_missing_class_and_invalid_geometry():
    bowtie = Polygon([(0, 0), (10, 10), (0, 10), (10, 0)])
    rows = frame(tank("same", bowtie, roof_type=None),
                 tank("same", box(2, 2, 4, 4)),
                 tank("pending", box(6, 6, 8, 8), review_status="pending"))
    footprints = frame({"item_id": "a", "year": 2023, "geometry": box(0, 0, 10, 10)})
    _, result = finalize(rows, footprints, "R", "2026-11-20")
    assert not result["passed"]
    assert result["issues"]["pending"]["count"] == 1
    assert result["issues"]["duplicate_accepted_id"]["count"] == 2
    assert result["issues"]["invalid_active_geometry"]["count"] == 1
    assert result["issues"]["accepted_missing_roof_type"]["count"] == 1


def chip(chip_id, x, y=20, width=120):
    transform = from_origin(x, y + 0.3 * width, 0.3, 0.3)
    return {"chip_id": chip_id, "year": 2023, "path": chip_id + ".tif", "affine": json.dumps(list(transform)[:6]),
            "geometry": box(x, y, x + 0.3 * width, y + 0.3 * width),
            "width": width, "height": width, "sha256": "fixture", "valid_fraction": 1.0,
            "source_item_ids": '["2023-a"]'}


def test_split_clips_edge_tanks_and_excludes_uncertain_views():
    chips = frame(chip("a", 15), chip("b", 115), chip("c", 215),
                  chip("outside-context", 90), chip("partial", 42),
                  chip("sliver", 46), chip("uncertain", 60))
    rows = frame(tank("a", box(30, 28, 48, 40)), tank("b", box(120, 28, 130, 40)),
                 tank("c", box(225, 28, 235, 40)),
                 tank("q", box(84, 28, 86, 33), review_status="uncertain"))
    ids = set(chips.chip_id) - {"outside-context"}
    plan, farms, dropped, _ = ds.build_plan(rows, chips, ids, set(), 20)
    by_chip = {item["row"].chip_id: item for item in plan}
    assert set(by_chip) == {"a", "b", "c", "partial", "outside-context"}
    edge_label = by_chip["partial"]["tanks"][0]
    assert edge_label.visible_ratio == pytest.approx(1 / 3) and edge_label.geometry.area == 72
    assert by_chip["a"]["split"] == by_chip["partial"]["split"]
    assert set(farms.values()) == set(ds.SPLITS)
    assert dropped == {"sliver": "only_border_slivers", "uncertain": "uncertain_tank"}
    assert ds.build_plan(rows.iloc[::-1], chips.iloc[::-1], ids, set(), 20)[1] == farms
    a, b = by_chip["a"], by_chip["b"]
    with pytest.raises(ValueError, match="Pixel-footprint leakage"):
        ds.verify_leakage([a, {"row": a["row"], "tanks": [], "split": b["split"]}])
    with pytest.raises(ValueError, match="Tank ID leakage"):
        ds.verify_leakage([a, {**b, "tanks": a["tanks"]}])


def test_farm_split_drops_bridges_and_keeps_both_roof_classes():
    chips = frame(chip("a", 10), chip("b", 54), chip("c", 215),
                  chip("mixed-farms", 34), chip("overlap-only", 20))
    rows = frame(tank("a1", box(29, 25, 44, 35)), tank("a2", box(29, 37, 44, 47), roof_type=CLASSES[1]),
                 tank("b1", box(56, 25, 68, 35)), tank("b2", box(56, 37, 68, 47), roof_type=CLASSES[1]),
                 tank("c1", box(220, 25, 232, 35)), tank("c2", box(220, 37, 232, 47), roof_type=CLASSES[1]))
    plan, farms, dropped, inventory = ds.build_plan(rows, chips, set(chips.chip_id), set(), 5)
    assert len(farms) == 3 and len(inventory.groupby("farm_id")) == 3
    assert {e["row"].chip_id for e in plan} == {"a", "b", "c"}
    assert dropped == {"mixed-farms": "split_boundary", "overlap-only": "split_boundary"}
    assert all(split["unique_tanks"] == 2 for split in ds.split_summary(plan).values())
    assert all(split["classes"][CLASSES[1]] == 1 for split in ds.split_summary(plan).values())


def test_reviewed_negatives_are_stratified_capped_and_buffered():
    positions = (100, 600, 1100)
    chips = frame(*(chip(f"positive-{x}-{i}", x + i / 2) for x in positions for i in range(12)),
                  chip("pond", 40), chip("road", 150), chip("other-nearby", 142),
                  chip("split-middle", 353), chip("unverified", 160), chip("uncertain", 170))
    rows = frame(*(tank(f"tank-{x}", box(x+11, 25, x+23, 35)) for x in positions),
                 tank("unknown", box(197, 25, 201, 35), review_status="uncertain"))
    eligible = {"pond", "road", "other-nearby", "split-middle", "uncertain"}
    plan, _, dropped, _ = ds.build_plan(rows, chips, set(chips.chip_id), eligible, 25,
                                       strata={"pond": "pond", "road": "road"})
    negative = [e for e in plan if not e["tanks"]]
    assert {e["row"].chip_id for e in negative} == {"pond", "road"}
    assert len({e["split"] for e in negative}) == 1
    assert dropped == {"other-nearby": "background_ratio", "split-middle": "background_split_buffer",
                       "uncertain": "uncertain_tank", "unverified": "background_not_verified"}


def test_yolo_export_cli_with_three_synthetic_rgbnir_chips(tmp_path, monkeypatch):
    monkeypatch.setattr("cushing.stage1.label_bundle.ROOT", tmp_path)
    chips = []
    labels = []
    for i in range(3):
        x = 10 + i * 100
        record = chip(f"chip-{i}", x)
        path = tmp_path / record["path"]
        with rasterio.open(path, "w", driver="GTiff", width=120, height=120, count=4,
                           dtype="uint8", crs=CRS, transform=ds.Affine(*json.loads(record["affine"])),
                           photometric="RGB", alpha="UNSPECIFIED") as dst:
            dst.write(np.full((4, 120, 120), 75, dtype=np.uint8))
            dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.undefined)
        record["sha256"] = sha256(path)
        chips.append(record)
        labels.extend([tank(f"tank-{i}-a", box(x+5, 25, x+20, 35), roof_type=CLASSES[0]),
                       tank(f"tank-{i}-b", box(x+30, 37, x+47, 47), roof_type=CLASSES[1])])
    labels.append(tank("tiny", box(44, 25, 53, 29)))
    index, review, context = [tmp_path / f"{stem}.gpkg" for stem in ("index", "review", "context")]
    frame(*chips).to_file(index, layer="chips")
    frame(*labels).to_file(review, layer="reviewed_tanks")
    frame(*chips)[["chip_id", "geometry"]].to_file(context, layer="labeling_chips")
    cli = ["export", "--labels", str(review), "--review-context", str(context),
           "--chip-index", str(index), "--cluster-distance-m", "15", "--output"]
    first = tmp_path / "plan"
    monkeypatch.setattr(sys, "argv", [*cli, str(first), "--plan-only"])
    ds.main()
    plan = json.loads((first / "split-manifest.json").read_text())
    assert {p["split"] for p in plan["farms"] if p["split"]} == set(ds.SPLITS)
    assert len(gpd.read_file(first / "test_review.gpkg", layer="test_chips")) == 1
    assert plan["uncovered_accepted_tank_ids"] == ["tiny"]
    independent = tmp_path / "independent.gpkg"
    test_id = next(key for key, split in plan["planned_chips"].items() if split == "test")
    i = int(test_id.split("-")[-1])
    test_tanks = labels[2*i:2*i+2]
    with pytest.raises(ValueError, match="independently drawn"):
        ds.check_review(frame(*test_tanks), test=True)
    frame(*({**label, "source": MANUAL} for label in test_tanks)).to_file(independent, layer="reviewed_tanks")
    out = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [*cli, str(out), "--test-labels", str(independent)])
    ds.main()
    manifest = json.loads((out / "split-manifest.json").read_text())
    assert manifest["planned_chips"] == plan["planned_chips"]
    assert not manifest["test_reserved"] and len(manifest["exported_chips"]) == 3
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == dict(enumerate(CLASSES[:2])) and data["test"] == "images/test"
    assert all([line.split()[0] for line in file.read_text().splitlines()] == ["0", "1"]
               for file in (out / "labels").rglob("*.txt"))
    for record in manifest["exported_chips"]:
        assert record["max_roundtrip_px"] < 0.5
        assert min(record["visible_area_ratios"].values()) == pytest.approx(6 / 17)
        with rasterio.open(out / "images" / record["split"] / (record["chip_id"] + ".tif")) as raster:
            assert raster.count == 3
            assert raster.dtypes == ("uint8",) * 3
            valid = raster.dataset_mask() > 0
            assert (~valid).sum() == record["masked_pixels"]
            assert (raster.read()[:, valid] == 75).all() and (raster.read()[:, ~valid] == 0).all()
            if record["chip_id"] == "chip-0":
                assert record["masked_tank_ids"] == ["tiny"] and record["masked_pixels"] > 0
    assert len({tank_id for record in manifest["exported_chips"] for tank_id in record["tank_ids"]}) == 6
