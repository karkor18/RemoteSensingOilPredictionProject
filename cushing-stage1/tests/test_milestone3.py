"""Synthetic checks for the Kaggle holdout and full-scene stitching."""
import json
from types import SimpleNamespace
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import yaml
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from shapely.geometry import box

from cushing.stage1 import kaggle_bundle, label_bundle, stitched_inference as stitch
from cushing.stage1.common import sha256


def make_chip(root, chip_id, x, *, valid=True):
    transform = from_origin(x, 4_000_000, 0.3, 0.3)
    width = 32
    path = root / f"{chip_id}.tif"
    pixels = np.stack([np.full((width, width), count, dtype=np.uint8) for count in (20, 40, 60, 80)])
    valid_mask = np.full((width, width), 255 if valid else 0, dtype=np.uint8)
    valid_mask[24, 24] = 0
    with rasterio.open(path, "w", driver="GTiff", count=4, width=width, height=width,
                       crs=stitch.CRS, transform=transform, dtype="uint8") as dst:
        dst.write(pixels)
        dst.write_mask(valid_mask)
        dst.colorinterp = (*stitch.RGB, ColorInterp.undefined)
    return {
        "chip_id": chip_id, "path": path.name, "year": 2023, "width": width, "height": width,
        "valid_fraction": float((valid_mask > 0).mean()), "sha256": sha256(path),
        "affine": json.dumps(list(transform)[:6]), "source_item_ids": json.dumps([chip_id + "-naip"]),
        "geometry": box(*rasterio.transform.array_bounds(width, width, transform)),
    }


class StubTensor(np.ndarray):
    def cpu(self):
        return self


class Boxes:
    def __init__(self, classes, scores):
        self.cls = np.array(classes).view(StubTensor)
        self.conf = np.array(scores).view(StubTensor)

    def __len__(self):
        return len(self.cls)


class Masks:
    def __init__(self, windows):
        self.windows = windows
        self.shape = (len(windows), 32, 32)

    def __len__(self):
        return len(self.windows)

    def cpu(self):
        return self

    def crops(self):
        for x0, y0, x1, y1 in self.windows:
            yield (x0, y0, x1, y1), np.ones((y1 - y0, x1 - x0), dtype=np.uint8)


class SyntheticYOLO:
    names = stitch.ROOF_CLASSES
    task = "segment"

    def __init__(self):
        self.predictions = iter((
            SimpleNamespace(boxes=Boxes([0, 0, 1], [0.9, 0.99, 0.95]),
                            masks=Masks([(10, 5, 17, 12), (0, 5, 5, 12), (23, 23, 26, 26)])),
            SimpleNamespace(boxes=Boxes([1, 1], [0.8, 0.7]),
                            masks=Masks([(4, 5, 11, 12), (16, 16, 20, 20)])),
        ))

    def predict(self, image, **kwargs):
        assert kwargs["retina_masks"] and kwargs["imgsz"] == 1024
        assert image[0, 0].tolist() == [60, 40, 20]
        assert image[24, 24].tolist() == [0, 0, 0]
        return [next(self.predictions)]


def test_stitch_rgb_bundle_rejects_partial_masks_and_deduplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(label_bundle, "ROOT", tmp_path)
    chips = gpd.GeoDataFrame([make_chip(tmp_path, name, x, valid=valid) for name, x, valid in (
        ("a", 700_000, True), ("b", 700_001.8, True), ("c", 700_003.6, False),
    )], crs=stitch.CRS)
    archive = tmp_path / "inference.zip"
    unpacked = tmp_path / "inference"
    kaggle_bundle.pack_inference(archive, tmp_path, chips, {
        "overlap_px": 26, "stride_px": 6, "resolution_m": 0.3,
    })
    with ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == {stitch.INFERENCE_MANIFEST, "rgb/a.tif", "rgb/b.tif", "rgb/c.tif"}
        bundle.extractall(unpacked)
    detections, counts = stitch.predict_detections(
        SyntheticYOLO(), unpacked / stitch.INFERENCE_MANIFEST, confidence=0.25, edge_px=2, device="0")
    assert dict(counts) == dict(chips=3, empty_chips=1, predictions=5, chip_edge=1, nodata=1, empty_mask=0)
    groups = stitch.spatial_nms(detections)
    assert groups == stitch.spatial_nms(reversed(detections))
    output = tmp_path / stitch.OUTPUT_NAME
    stitch.write_detections(output, groups)
    written = gpd.read_file(output, layer=stitch.LAYER)
    assert written.crs.to_epsg() == 32614
    assert len(written) == 2 and written.geometry.is_valid.all()
    winner = written.iloc[0]
    assert winner.roof_type == stitch.ROOF_CLASSES[0] and winner.chip_id == "a"
    assert winner.support_chips == 2 and json.loads(winner.chip_ids) == ["a", "b"]
    assert json.loads(winner.source_item_ids) == ["a-naip", "b-naip"]
    assert winner.geometry.bounds == pytest.approx((700_003, 3_999_996.4, 700_005.1, 3_999_998.5))
    assert winner.geometry.area == pytest.approx(49 * 0.3**2)


def test_empty_geopackage_keeps_metric_layer_and_schema(tmp_path):
    output = tmp_path / stitch.OUTPUT_NAME
    stitch.write_detections(output, stitch.spatial_nms([]))
    written = gpd.read_file(output, layer=stitch.LAYER)
    assert written.empty and written.crs.to_epsg() == 32614
    assert list(written.columns) == [*stitch.FIELDS, "geometry"]


def test_holdout_reuses_reserved_footprints_and_is_evaluation_only(tmp_path, monkeypatch):
    monkeypatch.setattr(label_bundle, "ROOT", tmp_path)
    chips = gpd.GeoDataFrame([make_chip(tmp_path, "reserved", 700_000)], crs=stitch.CRS)
    footprints = chips[["chip_id", "geometry"]].copy()
    tank = dict(tank_id="reviewed", roof_type=stitch.ROOF_CLASSES[1],
                geometry=box(700_002, 3_999_992, 700_006, 3_999_996))
    monkeypatch.setattr(kaggle_bundle.dataset, "check_review", lambda review: review)
    manifest = dict(planned_chips={"reserved": "test"}, min_visible_ratio=0.25,
                    min_visible_area_m2=1, max_background_ratio=0.15)
    review = gpd.GeoDataFrame([tank], crs=stitch.CRS)
    with pytest.raises(ValueError, match="footprints"):
        kaggle_bundle.review_entries(chips, manifest, footprints.iloc[:0], review)
    entries = kaggle_bundle.review_entries(chips, manifest, footprints, review)
    monkeypatch.setitem(kaggle_bundle.COUNTS, "test", (1, 0, 1, 0, 1))
    output = tmp_path / "test.zip"
    kaggle_bundle.pack_test(output, tmp_path / "test", entries, manifest)
    with ZipFile(output) as bundle:
        assert set(bundle.namelist()) == {
            "test.yaml", kaggle_bundle.TEST_MANIFEST, "images/test/reserved.tif", "labels/test/reserved.txt"}
        cfg = yaml.safe_load(bundle.read("test.yaml"))
        assert cfg == {"train": None, "val": None, "test": "images/test", "names": stitch.ROOF_CLASSES}
        manifest = json.loads(bundle.read(kaggle_bundle.TEST_MANIFEST))
        assert manifest["use"] == "post_training_evaluation_only" and manifest["chip_count"] == 1
        assert manifest["chips"][0]["tank_ids"] == ["reviewed"]
        assert bundle.read("labels/test/reserved.txt").startswith(b"1 ")
