"""Offline unit tests and baseline-vs-candidate comparisons for Phase 2.3AA controller v2.0."""

from __future__ import annotations

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FrankaPegInHoleController,
)
from probe1_3d.franka_peginhole_controller_v2 import (
    CONTROLLER_V2_VERSION,
    FrankaPegInHoleControllerV2,
)

HOLE_XYZ = (0.4926, -0.01173, 0.035)


def test_altitude_hold_commands_positive_z_on_droop_unlike_v1() -> None:
    v1 = FrankaPegInHoleController()
    v2 = FrankaPegInHoleControllerV2()
    # Peg radially 31 mm away and sagging 15 mm below the 0.075 m approach hover plane.
    tip = np.array([0.4615, -0.0107, 0.060], dtype=np.float32)
    vel = np.array([0.05, 0.0, -0.05], dtype=np.float32)
    cf = np.zeros(3, dtype=np.float32)

    r1 = v1.compute_safe_action(
        step_idx=10, num_steps=400, q_curr=FRANKA_HOME_Q_RAD,
        hole_center_xyz=HOLE_XYZ, contact_force_n=cf, action_scale=0.015,
        peg_tip_pos_m=tip, peg_tip_velocity_m_s=vel,
    )
    r2 = v2.compute_safe_action(
        step_idx=10, num_steps=400, q_curr=FRANKA_HOME_Q_RAD,
        hole_center_xyz=HOLE_XYZ, contact_force_n=cf, action_scale=0.015,
        peg_tip_pos_m=tip, peg_tip_velocity_m_s=vel,
    )
    assert r1.commanded_cartesian_delta_m[2] == 0.0  # baseline v1 has zero Z feedback
    assert r2.commanded_cartesian_delta_m[2] > 0.0   # candidate v2 actively lifts back to hover plane
    assert r2.altitude_hold_active is True
    assert r2.controller_version == CONTROLLER_V2_VERSION
    assert r2.insertion_allowed is False


def test_insertion_blocked_above_clearance_and_allowed_when_aligned_and_settled() -> None:
    v2 = FrankaPegInHoleControllerV2()
    cf = np.zeros(3, dtype=np.float32)

    # Misaligned at 0.5007 mm (exact ep01 closest approach, outside 0.2925 mm fine threshold).
    r_miss = v2.compute_safe_action(
        step_idx=200, num_steps=400, q_curr=FRANKA_HOME_Q_RAD,
        hole_center_xyz=HOLE_XYZ, contact_force_n=cf,
        peg_tip_pos_m=np.array([0.4926 - 0.0005007, -0.01173, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
    )
    assert r_miss.insertion_allowed is False
    assert r_miss.task_stage == "alignment"

    # Aligned at 0.15 mm (< 0.2925 mm) and settled at hover -> insertion allowed.
    r_ok = v2.compute_safe_action(
        step_idx=201, num_steps=400, q_curr=FRANKA_HOME_Q_RAD,
        hole_center_xyz=HOLE_XYZ, contact_force_n=cf,
        peg_tip_pos_m=np.array([0.4926 - 0.00015, -0.01173, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
    )
    assert r_ok.insertion_allowed is True
    assert r_ok.task_stage == "insertion"
    assert r_ok.commanded_cartesian_delta_m[2] < 0.0


def test_altitude_safety_lift_when_too_low_and_misaligned() -> None:
    v2 = FrankaPegInHoleControllerV2()
    res = v2.compute_safe_action(
        step_idx=50, num_steps=400, q_curr=FRANKA_HOME_Q_RAD,
        hole_center_xyz=HOLE_XYZ, contact_force_n=np.zeros(3, dtype=np.float32),
        peg_tip_pos_m=np.array([0.4615, -0.0107, 0.036], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.05, 0.0, -0.05], dtype=np.float32),
    )
    assert res.task_stage == "recovery"
    assert res.controller_state == "ALTITUDE_SAFETY_LIFT"
    assert res.commanded_cartesian_delta_m[0] == 0.0
    assert res.commanded_cartesian_delta_m[1] == 0.0
    assert res.commanded_cartesian_delta_m[2] > 0.0


def test_recovery_budget_exceeded_fails_closed() -> None:
    v2 = FrankaPegInHoleControllerV2(max_recovery_cycles=2, recovery_steps_per_cycle=2)
    high_force = np.array([0.0, 0.0, 50.0], dtype=np.float32)
    tip = np.array([0.4615, -0.0107, 0.075], dtype=np.float32)
    vel = np.zeros(3, dtype=np.float32)

    rejected = False
    for s in range(10):
        res = v2.compute_safe_action(
            step_idx=s, num_steps=400, q_curr=FRANKA_HOME_Q_RAD,
            hole_center_xyz=HOLE_XYZ, contact_force_n=high_force,
            peg_tip_pos_m=tip, peg_tip_velocity_m_s=vel,
        )
        if res.rejected:
            rejected = True
            assert res.rejection_reason == "recovery_budget_exceeded"
            break
    assert rejected is True


def test_invalid_feedback_and_joint_limits_enforced() -> None:
    v2 = FrankaPegInHoleControllerV2()
    r_missing = v2.compute_safe_action(
        step_idx=0, num_steps=400, q_curr=FRANKA_HOME_Q_RAD,
        hole_center_xyz=HOLE_XYZ, contact_force_n=None,
        peg_tip_pos_m=None, peg_tip_velocity_m_s=None,
    )
    assert r_missing.rejected is True
    assert r_missing.controller_state == "FAIL_CLOSED"

    r_ok = v2.compute_safe_action(
        step_idx=0, num_steps=400, q_curr=FRANKA_HOME_Q_RAD,
        hole_center_xyz=HOLE_XYZ, contact_force_n=np.zeros(3, dtype=np.float32),
        peg_tip_pos_m=np.array([0.3394, 0.0, 0.1994], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
    )
    assert r_ok.rejected is False
    assert np.all(r_ok.q_target >= FRANKA_JOINT_LOWER_RAD - 1e-6)
    assert np.all(r_ok.q_target <= FRANKA_JOINT_UPPER_RAD + 1e-6)
