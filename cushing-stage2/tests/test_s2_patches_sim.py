import struct
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shapely.geometry import Point

from cushing_stage2 import extract_s2_patches as extractor
from cushing_stage2 import features, plot_shadow_demo
from cushing_stage2.registry import FLOATING_ROOF
from cushing_stage2.sentinel_checkpoints import process_year
from cushing_stage2.sentinel_grid import EPSG, build_grid
from cushing_stage2.shadow_sim import PixelGrid, simulate_shadow
from cushing_stage2.stac_discovery import CATALOG_SCHEMAS, catalog_path


def test_clear_scene_filter_counts_distinct_tanks_at_inclusive_threshold():
    observations = pd.DataFrame([
        ("clear", "a", 0.5), ("clear", "b", 0.8), ("clear", "b", 0.8), ("clear", "c", 0.49),
        ("thin", "a", 1.0), ("thin", "b", np.nan), ("cloudy", "a", 0.02),
    ], columns=["item_id", "tank_id", "valid_pixel_frac"])
    catalog = pa.table({"item_id": ["catalog-only", "cloudy", "clear", "thin"]})
    assert extractor.select_clear_scenes(observations, catalog, 2) == [
        {"item_id": "clear", "tank_ids": ["a", "b"]},
    ]
    assert [item["item_id"] for item in extractor.select_clear_scenes(observations, catalog)] == ["clear", "thin"]
    assert extractor.select_clear_scenes(observations, catalog, 20) == []
    with pytest.raises(ValueError, match="at least one"):
        extractor.select_clear_scenes(observations, catalog, 0)


def registry():
    centers = [(500035.0, 4000055.0), (500183.0, 4000032.0), (500287.0, 4000111.0)]
    radii = [40.0, 44.0, 48.0]
    return gpd.GeoDataFrame({
        "tank_id": ["a", "b", "c"], "roof_type": FLOATING_ROOF, "radius_m": radii,
        "center_x": [x for x, _ in centers], "center_y": [y for _, y in centers],
        "rim_height_m": 18.0, "shell_capacity_bbl": 400000, "lidar_qa_status": "measured",
    }, geometry=[Point(x, y).buffer(r) for (x, y), r in zip(centers, radii, strict=True)], crs=32614)


def test_extractor_cli_reads_only_selected_scene_and_resumes(tmp_path, monkeypatch):
    footprints = registry().iloc[:1]
    grid = build_grid(footprints)
    monkeypatch.setattr(extractor, "load_cushing", lambda _: (footprints, footprints, grid))
    registry_path = tmp_path / "registry.parquet"
    footprints.to_parquet(registry_path)
    observations = tmp_path / features.S2_OBSERVATIONS
    observations.parent.mkdir(parents=True)
    pd.DataFrame({"item_id": ["clear", "cloudy"], "tank_id": ["a", "a"],
                  "valid_pixel_frac": [0.5, 0.4]}).to_parquet(observations)
    timestamp = datetime(2024, 2, 10, 17, tzinfo=timezone.utc)
    catalog = catalog_path(tmp_path, "s2")
    catalog.parent.mkdir(parents=True)
    items = [{"item_id": item_id, "datetime_utc": timestamp, "date_utc": timestamp.date(), "epsg": EPSG}
             for item_id in ("clear", "cloudy")]
    pq.write_table(pa.Table.from_pylist(items, schema=CATALOG_SCHEMAS["s2"]), catalog)

    stac = Mock()
    open_stac = Mock(return_value=stac)
    monkeypatch.setattr(extractor, "open_stac", open_stac)
    assets = {band: SimpleNamespace(href=band) for band in ("B02", "B03", "B04", "SCL", "product-metadata")}
    sign = Mock(return_value=SimpleNamespace(assets=assets))
    monkeypatch.setattr(extractor, "signed_scene", sign)
    xml = b"<product><BOA_QUANTIFICATION_VALUE>10000</BOA_QUANTIFICATION_VALUE></product>"
    http = MagicMock()
    http.__enter__.return_value.get.return_value.content = xml
    monkeypatch.setattr(extractor.requests, "Session", lambda: http)
    dn = {"B02": 1000, "B03": 2000, "B04": 3000, "SCL": 4}
    read_band = Mock(side_effect=lambda asset, grid, **_: np.full(grid.shape, dn[asset.href], dtype=np.float32))
    monkeypatch.setattr(extractor, "read_aoi_band", read_band)

    args = ["--registry-path", str(registry_path)]
    assert extractor.main(args, root=tmp_path) == 0
    sign.assert_called_once_with(stac.get_collection.return_value, "clear", tuple(assets))
    assert read_band.call_count == 4
    saved = features.read_patches(tmp_path / features.S2_PATCH_FILE)
    assert saved.item_id.tolist() == ["clear"]
    image, _ = features.patch_image_grid(next(saved.itertuples()))
    np.testing.assert_array_equal(image, np.full(image.shape, np.float16(0.2)))
    open_stac.reset_mock()
    assert extractor.main(args, root=tmp_path) == 0
    open_stac.assert_not_called()


def synthetic_patch(tanks, grid, windows, tank_id, fill, azimuth, elevation, day, *, shifted=False):
    timestamp = datetime(2024, 1, day, 17, tzinfo=timezone.utc)
    scene = {"item_id": f"item-{tank_id}", "date_utc": timestamp.date(), "datetime_utc": timestamp,
             "tank_ids": [tank_id]}
    prepared = tanks.loc[tank_id]
    row = dict(item_id=scene["item_id"], tank_id=tank_id, datetime_utc=timestamp, date_utc=timestamp.date(),
               valid_pixel_count=25, valid_pixel_frac=0.9, exterior_valid_pixel_count=20,
               brightness_mean=0.25, exterior_brightness_median=0.2,
               solar_azimuth_deg=azimuth, solar_elevation_deg=elevation, **prepared.to_dict())
    tank, grid_azimuth = features.shadow_geometry(pd.Series(row))
    if shifted:
        tank = replace(tank, center_x=tank.center_x + 2.5, center_y=tank.center_y - 2.5)
    north = grid.bounds[3]
    west = grid.bounds[0]
    brightness = 0.33 - 0.20 * simulate_shadow(
        tank, PixelGrid(west, north, grid.shape), grid_azimuth, elevation, [fill],
    )[0]
    col = int((tank.center_x - west) // 10)
    line = int((north - tank.center_y) // 10)
    scl = np.full(grid.shape, 4, dtype=np.uint8)
    scl[line, col] = 9
    brightness[line, col] = 0.75
    patch = extractor.crop_patches(scene, windows, brightness, scl)[0]
    return scene, row, patch, (line, col)


def test_patch_coordinate_round_trip_with_checkpoint_and_match(tmp_path):
    footprints = registry().iloc[:1]
    tanks = features.prepare_tanks(footprints)
    grid = build_grid(footprints)
    windows = extractor.tank_windows(footprints, grid)
    scene, obs, patch, (line, col) = synthetic_patch(tanks, grid, windows, "a", 0.35, 123., 27., 4, shifted=True)
    checkpoint = tmp_path / "s2_patches_2024.parquet"
    signature = "fixture"
    info = process_year(checkpoint, [scene], extractor.PATCH_SCHEMA, signature, lambda _: [patch],
                        time_column="date_utc")
    assert info["succeeded"] == info["rows"] == 1
    info = process_year(checkpoint, [scene], extractor.PATCH_SCHEMA, signature,
                        lambda _: pytest.fail("Checkpoint should have been reused."), time_column="date_utc")
    assert info["succeeded"] == 1
    merged = tmp_path / features.S2_PATCH_FILE
    extractor.merge_years([checkpoint], merged)
    schema = pq.read_schema(merged)
    assert schema.metadata[b"crs"] == b"EPSG:32614"
    assert schema.field("visible_brightness").type.value_type.value_type == pa.float16()
    assert schema.field("scl_clear_mask").type.value_type.value_type == pa.uint8()

    patches = features.read_patches(merged)
    row = next(patches.itertuples())
    image, cropped_grid = features.patch_image_grid(row)
    r, c, _, _ = windows["a"]
    assert (cropped_grid.x0, cropped_grid.y0, cropped_grid.pixel_size) == (499980, 4000110, 10)
    assert cropped_grid.shape == (11, 11)
    assert grid.transform @ (col + 0.5, line + 0.5) == (
        cropped_grid.x0 + (col - c.start + 0.5) * 10, cropped_grid.y0 - (line - r.start + 0.5) * 10,
    )
    assert np.isnan(image[line - r.start, col - c.start])
    assert features.patch_image_grid(row._replace(pixel_size=5.0))[1].pixel_size == 5.0
    with pytest.raises(ValueError, match="10 m or a finer grid"):
        features.patch_image_grid(row._replace(pixel_size=11.0))
    result = features.optical_features(pd.DataFrame([obs]), tanks, patches).iloc[0]
    assert result.patch_supplied
    assert result.sim_fill_frac == pytest.approx(0.35)
    assert result.sim_r2 > 0.999


def test_render_shadow_demo_from_synthetic_patches(tmp_path, monkeypatch):
    footprints = registry()
    tanks = features.prepare_tanks(footprints)
    grid = build_grid(footprints)
    windows = extractor.tank_windows(footprints, grid)
    obs, patches = [], []
    for tank_id, fill, azimuth, elevation, day in [
        ("a", 0.15, 105., 23., 2), ("b", 0.4, 145., 35., 3), ("c", 0.7, 185., 45., 4),
    ]:
        scene, observation, patch, _ = synthetic_patch(tanks, grid, windows, tank_id, fill, azimuth, elevation, day)
        obs.append(observation)
        patches.append({**scene, **patch})
    registry_path = tmp_path / "registry.parquet"
    footprints.to_parquet(registry_path)
    output_patches = tmp_path / features.S2_PATCH_FILE
    output_patches.parent.mkdir(parents=True)
    pd.DataFrame(obs).to_parquet(tmp_path / features.S2_OBSERVATIONS)
    pq.write_table(pa.Table.from_pylist(patches, schema=extractor.PATCH_SCHEMA), output_patches)

    render = plot_shadow_demo.render_shadow_demo

    def check_examples(examples, output):
        assert [example.tank_id for example in examples] == ["a", "b", "c"]
        assert [example.fit.sim_fill_frac for example in examples] == pytest.approx([0.15, 0.4, 0.7])
        assert all(example.fit.sim_r2 > 0.999 for example in examples)
        render(examples, output)

    monkeypatch.setattr(plot_shadow_demo, "render_shadow_demo", check_examples)
    assert plot_shadow_demo.main(["--registry-path", str(registry_path)], root=tmp_path) == 0
    png = (tmp_path / plot_shadow_demo.DEMO_FIGURE).read_bytes()
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert struct.unpack_from(">II", png, 16) == (3150, 3450)
    density = png.index(b"pHYs") + 4
    x, y, units = struct.unpack_from(">IIB", png, density)
    assert units == 1 and x == y and x * 0.0254 == pytest.approx(300, abs=0.01)
