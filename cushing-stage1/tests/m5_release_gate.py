"""Explicit release gate. Run after materializing the Milestone 5 registry."""

import json
from math import isclose

from cushing.stage1.common import sha256
from cushing.stage1.export_registry import FINAL, GT_COUNT, MISSING_HEIGHT_FLAGS, NAME, validate_exports


def test_canonical_stage2_registry():
    tanks = validate_exports(FINAL)
    qa = json.loads((FINAL / f"{NAME}_qa.json").read_text(encoding="utf-8"))
    for name in (f"{NAME}.parquet", f"{NAME}.geojson"):
        assert sha256(FINAL / name) == qa["export_sha256"][name]
    rows = {row["tank_id"]: row for row in qa["tanks"]}
    assert len(qa["tanks"]) == len(rows) == GT_COUNT
    assert tanks.active_2025.all()
    assert qa["m3_full_scene"]["matched"] == 430
    unmatched = set(tanks.loc[tanks.confidence.isna(), "tank_id"])
    assert unmatched == set(qa["m3_full_scene"]["gt_only"])
    assert len({r["detection_id"] for r in rows.values() if r["detection_id"]}) == 430
    for tank in tanks.itertuples():
        row = rows[tank.tank_id]
        if tank.lidar_qa_status == "unresolved":
            assert MISSING_HEIGHT_FLAGS.intersection(row["qa_flags"])
        else:
            assert isclose(tank.rim_height_m, row["rim_height_m"], rel_tol=0, abs_tol=1e-12)
        if tank.tank_id not in unmatched:
            assert abs(tank.confidence - row["detection_confidence"]) < 1e-12
