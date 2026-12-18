"""Regression tests for filtered `force_matrix_w` peg-wall contact extraction."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.isaac_live_scene import (  # noqa: E402
    LivePegInHoleSceneSpec,
    build_contact_sensor_filter_paths,
    extract_filtered_peg_wall_contact_force,
    validate_contact_and_wrench_outputs,
)


def test_force_matrix_w_excludes_gripper_coupling_and_preserves_wall_filters() -> None:
    # Simulate 38,500 N gripper/FixedJoint coupling in net_forces_w while peg is in free air (0 N on walls)
    fm_free_air = np.zeros((1, 1, 4, 3), dtype=np.float32)
    net_coupling = np.array([[[0.0, 0.0, 38500.0]]], dtype=np.float32)
    sensor_free = SimpleNamespace(
        data=SimpleNamespace(net_forces_w=net_coupling, force_matrix_w=fm_free_air)
    )
    cw_free = validate_contact_and_wrench_outputs(contact_sensor_obj=sensor_free)
    fw_free = cw_free["filtered_wall_contact"]
    assert fw_free["passed"] is True
    assert fw_free["force_norm_n"] == 0.0
    assert np.allclose(fw_free["net_wall_force_n"], [0.0, 0.0, 0.0])

    # Simulate real wall contact on wall_pos_x (idx 0) and wall_neg_y (idx 3)
    fm_contact = np.zeros((1, 1, 4, 3), dtype=np.float32)
    fm_contact[0, 0, 0, :] = [3.0, 0.0, 0.0]
    fm_contact[0, 0, 3, :] = [0.0, -4.0, 0.0]
    sensor_hit = SimpleNamespace(
        data=SimpleNamespace(net_forces_w=net_coupling, force_matrix_w=fm_contact)
    )
    res = extract_filtered_peg_wall_contact_force(sensor_hit)
    assert res["passed"] is True
    assert res["source"] == "force_matrix_w"
    assert np.allclose(res["net_wall_force_n"], [3.0, -4.0, 0.0])
    assert abs(res["force_norm_n"] - 5.0) < 1e-5
    assert res["per_filter_norms_n"] == [3.0, 0.0, 0.0, 4.0]


def test_force_matrix_w_missing_nan_and_wrong_shape_fail_closed() -> None:
    net_coupling = np.array([[[0.0, 0.0, 38500.0]]], dtype=np.float32)

    # Missing force_matrix_w must NEVER fall back to net_forces_w
    sensor_missing = SimpleNamespace(data=SimpleNamespace(net_forces_w=net_coupling, force_matrix_w=None))
    res_miss = extract_filtered_peg_wall_contact_force(sensor_missing)
    assert res_miss["passed"] is False
    assert res_miss["status"] == "UNAVAILABLE"
    assert res_miss["net_wall_force_n"] is None

    # NaN in force_matrix_w must fail closed
    fm_nan = np.zeros((1, 1, 4, 3), dtype=np.float32)
    fm_nan[0, 0, 1, 2] = np.nan
    sensor_nan = SimpleNamespace(data=SimpleNamespace(net_forces_w=net_coupling, force_matrix_w=fm_nan))
    res_nan = extract_filtered_peg_wall_contact_force(sensor_nan)
    assert res_nan["passed"] is False
    assert res_nan["status"] == "FAILED"
    assert res_nan["net_wall_force_n"] is None

    # Wrong filter count must fail closed
    fm_wrong_filters = np.zeros((1, 1, 2, 3), dtype=np.float32)
    sensor_wf = SimpleNamespace(data=SimpleNamespace(net_forces_w=net_coupling, force_matrix_w=fm_wrong_filters))
    res_wf = extract_filtered_peg_wall_contact_force(sensor_wf)
    assert res_wf["passed"] is False
    assert res_wf["status"] == "FAILED"

    # Verify filter ordering matches HoleFixture wall_pos_x, wall_neg_x, wall_pos_y, wall_neg_y
    paths = build_contact_sensor_filter_paths(LivePegInHoleSceneSpec())
    assert [p.split("/")[-1] for p in paths] == ["wall_pos_x", "wall_neg_x", "wall_pos_y", "wall_neg_y"]
