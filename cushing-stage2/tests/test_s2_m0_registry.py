import geopandas as gpd
import pyarrow.parquet as pq
import pytest
from shapely.geometry import box

from cushing_stage2.registry import (
    DEFAULT_REGISTRY,
    FLOATING_ROOF,
    HEIGHT_COLUMNS,
    load_registry,
    summarize_heights,
)


@pytest.fixture
def synthetic_registry(tmp_path):
    path = tmp_path / "tanks.parquet"
    registry = gpd.GeoDataFrame(
        {
            "tank_id": ["floating-a", "fixed-a", "floating-b"],
            "roof_type": [FLOATING_ROOF, "fixed_or_domed_roof", FLOATING_ROOF],
            "rim_height_m": [12.0, 10.0, None],
            "shell_capacity_bbl": [500_000, 350_000, None],
            "lidar_qa_status": ["measured_with_flags", "measured", "unresolved"],
        },
        geometry=[box(500000 + i * 30, 3990000, 500020 + i * 30, 3990020) for i in range(3)],
        crs="EPSG:32614",
    )
    registry.to_parquet(path, index=False)
    return path, registry


def test_load_registry_filters_without_altering_source(synthetic_registry):
    path, source = synthetic_registry
    original = path.read_bytes()
    tanks = load_registry(path)
    assert tanks["tank_id"].tolist() == ["floating-a", "floating-b"]
    assert tanks.crs.to_epsg() == 32614
    assert tanks.geometry.tolist() == source.geometry.iloc[[0, 2]].tolist()
    assert tanks["shell_capacity_bbl"].isna().tolist() == [False, True]
    assert summarize_heights(tanks) == {
        "tanks": 2,
        "measured_heights": 1,
        "null_heights": 1,
        "lidar_qa_status": {"measured": 0, "measured_with_flags": 1, "unresolved": 1},
    }
    assert path.read_bytes() == original


def test_stage1_handoff_counts_if_available():
    if not DEFAULT_REGISTRY.is_file():
        pytest.skip("Local Stage 1 registry is absent.")

    # Read only the compact height/QA columns and file metadata for the real handoff.
    metadata = pq.read_metadata(DEFAULT_REGISTRY)
    assert metadata.num_rows == 431
    assert b"geo" in metadata.metadata
    tanks = pq.read_table(
        DEFAULT_REGISTRY, columns=list(HEIGHT_COLUMNS), filters=[("roof_type", "=", FLOATING_ROOF)],
    ).to_pandas()
    counts = summarize_heights(tanks)
    assert counts["tanks"] == 353
    assert counts["measured_heights"] == 346
    assert counts["null_heights"] == counts["lidar_qa_status"]["unresolved"] == 7
