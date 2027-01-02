"""AC.37P5 — Offline tests for production four-wall normal + friction force integration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from probe1_3d.isaac_live_scene import (
    LivePegInHoleSceneSpec,
    build_contact_sensor_filter_paths,
    extract_filtered_peg_wall_contact_force,
)


def test_production_scene_enables_track_friction_forces_and_four_walls() -> None:
    spec = LivePegInHoleSceneSpec()
    paths = build_contact_sensor_filter_paths(spec)
    assert len(paths) == 4
    assert [p.rsplit("/", 1)[-1] for p in paths] == [
        "wall_pos_x",
        "wall_neg_x",
        "wall_pos_y",
        "wall_neg_y",
    ]
    src = Path(__file__).resolve().parents[1] / "src" / "probe1_3d" / "isaac_live_scene.py"
    text = src.read_text(encoding="utf-8")
    assert "track_friction_forces=True" in text


def test_four_wall_normal_friction_and_resultant_without_double_counting() -> None:
    normal = np.zeros((1, 1, 4, 3), dtype=np.float32)
    friction = np.zeros((1, 1, 4, 3), dtype=np.float32)
    # Simultaneous contact on wall_pos_x (0) and wall_neg_y (3)
    normal[0, 0, 0] = [-10.0, 0.0, 5.0]
    friction[0, 0, 0] = [0.0, 1.5, -2.0]
    normal[0, 0, 3] = [0.0, 8.0, 2.0]
    friction[0, 0, 3] = [-1.0, 0.0, -0.5]

    sensor = SimpleNamespace(
        data=SimpleNamespace(
            force_matrix_w=normal,
            friction_forces_w=friction,
            # Deliberately huge net_forces_w to prove zero double-counting / substitution
            net_forces_w=np.array([[[999.0, 999.0, 999.0]]], dtype=np.float32),
        )
    )
    res = extract_filtered_peg_wall_contact_force(sensor, require_friction=True)
    assert res["passed"] is True
    assert res["source"] == "force_matrix_w+friction_forces_w"
    assert res["shape"] == [1, 1, 4, 3]
    assert res["friction_available"] is True
    assert res["torque_available"] is False
    assert res["wrench_6d_available"] is False
    assert np.allclose(res["net_wall_force_n"], [-10.0, 8.0, 7.0])
    assert np.allclose(res["net_wall_friction_force_n"], [-1.0, 1.5, -2.5])
    assert np.allclose(res["net_wall_resultant_force_n"], [-11.0, 9.5, 4.5])
    assert res["per_filter_resultant_vectors_n"][0] == pytest.approx([-10.0, 1.5, 3.0])
    assert res["per_filter_resultant_vectors_n"][3] == pytest.approx([-1.0, 8.0, 1.5])


def test_missing_friction_fails_closed_when_required_and_never_fabricates_zero() -> None:
    normal = np.zeros((1, 1, 4, 3), dtype=np.float32)
    normal[0, 0, 1] = [5.0, 0.0, 0.0]
    sensor = SimpleNamespace(data=SimpleNamespace(force_matrix_w=normal, friction_forces_w=None))

    strict = extract_filtered_peg_wall_contact_force(sensor, require_friction=True)
    assert strict["passed"] is False
    assert strict["friction_available"] is False
    assert strict["net_wall_friction_force_n"] is None
    assert strict["net_wall_resultant_force_n"] is None

    legacy = extract_filtered_peg_wall_contact_force(sensor, require_friction=False)
    assert legacy["passed"] is True
    assert legacy["friction_available"] is False
    assert legacy["net_wall_resultant_force_n"] is None
    assert "friction_warning" in legacy


def test_mismatched_friction_shape_and_nan_fail_closed() -> None:
    normal = np.zeros((1, 1, 4, 3), dtype=np.float32)
    bad_shape = np.zeros((1, 1, 3, 3), dtype=np.float32)
    sensor_shape = SimpleNamespace(data=SimpleNamespace(force_matrix_w=normal, friction_forces_w=bad_shape))
    assert extract_filtered_peg_wall_contact_force(sensor_shape, require_friction=True)["passed"] is False

    bad_nan = np.zeros((1, 1, 4, 3), dtype=np.float32)
    bad_nan[0, 0, 2, 1] = float("nan")
    sensor_nan = SimpleNamespace(data=SimpleNamespace(force_matrix_w=normal, friction_forces_w=bad_nan))
    assert extract_filtered_peg_wall_contact_force(sensor_nan, require_friction=True)["passed"] is False


def test_missing_wall_filter_count_fails_closed() -> None:
    only_three = np.zeros((1, 1, 3, 3), dtype=np.float32)
    sensor = SimpleNamespace(data=SimpleNamespace(force_matrix_w=only_three, friction_forces_w=only_three))
    res = extract_filtered_peg_wall_contact_force(sensor, expected_num_filters=4, require_friction=True)
    assert res["passed"] is False
    assert "Expected 4" in res["reason"]
