"""Mandatory regression tests for Smoke-11 geometry-gated peg-in-hole controller."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.franka_peginhole_controller import (  # noqa: E402
    FRANKA_HOME_Q_RAD,
    FRANKA_MAX_JOINT_ACC_RAD_S2,
    FRANKA_MAX_JOINT_VEL_RAD_S,
    FrankaPegInHoleController,
    compute_franka_7dof_fk_and_jacobian,
    evaluate_episode_outcome,
)
from probe1_3d.isaac_live_scene import compute_peg_tip_pos_w  # noqa: E402

HOLE_XYZ = (0.50, 0.0, 0.035)


def test_01_gross_xy_misalignment_blocks_descent_and_insertion() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(1)
    # 50 mm away in X, well above hole
    res = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.450, 0.0, 0.150], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert not res.rejected
    assert res.controller_state == "XY_APPROACH"
    assert res.commanded_cartesian_delta_m[0] > 0.0
    assert res.commanded_cartesian_delta_m[2] == 0.0
    assert res.descent_gate_active is True
    assert res.insertion_allowed is False


def test_02_coarse_alignment_allows_hover_only_not_insertion() -> None:
    ctrl = FrankaPegInHoleController(coarse_alignment_threshold_m=0.005)
    ctrl.reset(2)
    # 4 mm away in X, above hover plane (z=0.100 > 0.043)
    res_above = ctrl.compute_safe_action(
        step_idx=10,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.496, 0.0, 0.100], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert res_above.controller_state == "SAFE_HOVER"
    assert res_above.insertion_allowed is False
    assert res_above.commanded_cartesian_delta_m[2] < 0.0

    # At hover plane (z=0.043), still 4 mm misaligned -> FINE_ALIGNMENT holds Z=0
    res_hover = ctrl.compute_safe_action(
        step_idx=11,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.496, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert res_hover.controller_state == "FINE_ALIGNMENT"
    assert res_hover.commanded_cartesian_delta_m[2] == 0.0
    assert res_hover.insertion_allowed is False


def test_03_fine_alignment_opens_insertion_gate() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(3)
    # Within fine threshold (0.2925 mm): 0.1 mm off-center at hover height
    res = ctrl.compute_safe_action(
        step_idx=50,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.5001, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
        contact_sensor_valid=True,
    )
    assert res.controller_state == "INSERTION"
    assert res.task_stage == "insertion"
    assert res.insertion_allowed is True
    assert res.descent_gate_active is False
    assert res.commanded_cartesian_delta_m[2] < 0.0


def test_04_misalignment_during_insertion_stops_descent_and_retracts() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(4)
    # Inside hole (z=0.025 < 0.035) but drifted 2 mm off-center (> fine_thresh)
    res = ctrl.compute_safe_action(
        step_idx=80,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.502, 0.0, 0.025], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        action_scale=0.015,
    )
    assert res.controller_state == "RETRACT_MISALIGNED"
    assert res.insertion_allowed is False
    assert res.descent_gate_active is True
    assert res.commanded_cartesian_delta_m[2] > 0.0


def test_05_real_contact_outside_aperture_does_not_authorize_insertion() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(5)
    # At hole mouth height (z=0.035), 10 mm off-center, 5 N wall contact
    res = ctrl.compute_safe_action(
        step_idx=60,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.490, 0.0, 0.035], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.array([0.0, 0.0, 5.0], dtype=np.float32),
        action_scale=0.015,
    )
    assert res.task_stage == "contact"
    assert res.controller_state == "CONTACT_MISALIGNED"
    assert res.insertion_allowed is False
    assert res.commanded_cartesian_delta_m[2] >= 0.0


def test_06_peg_tip_vs_peg_center_discrepancy_uses_peg_tip() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(6)
    # Peg center is at hole XY (0.50, 0.0), but peg is tilted 45 deg around Y
    peg_center = np.array([0.50, 0.0, 0.10], dtype=np.float32)
    angle = math.radians(135.0)  # rotated from upright so tip tilts in +X
    peg_quat = np.array([math.cos(angle / 2.0), 0.0, math.sin(angle / 2.0), 0.0], dtype=np.float32)
    peg_tip = compute_peg_tip_pos_w(peg_center, peg_quat, peg_length_m=0.060)
    assert abs(float(peg_tip[0]) - 0.50) > 0.015  # > 15 mm tip offset despite aligned center

    res = ctrl.compute_safe_action(
        step_idx=20,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=peg_tip,
        obj_pos_m=peg_center,
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert res.controller_state == "XY_APPROACH"
    assert res.commanded_cartesian_delta_m[2] == 0.0
    assert res.insertion_allowed is False


def test_07_peg_below_hole_entrance_and_misaligned_retracts() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(7)
    res = ctrl.compute_safe_action(
        step_idx=120,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.508, -0.071, 0.002], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.array([0.0, 0.0, 4.0], dtype=np.float32),
        action_scale=0.015,
    )
    assert res.controller_state == "RETRACT_MISALIGNED"
    assert res.commanded_cartesian_delta_m[2] > 0.0
    assert res.insertion_allowed is False


def test_08_missing_or_invalid_geometry_fails_closed() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(8)

    res_missing = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=None,
        obj_pos_m=np.array([0.50, 0.0, 0.05], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert res_missing.rejected is True
    assert res_missing.controller_state == "FAIL_CLOSED"
    assert res_missing.insertion_allowed is False

    res_nan = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([np.nan, 0.0, 0.10], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert res_nan.rejected is True
    assert res_nan.controller_state == "FAIL_CLOSED"

    # Invalid contact sensor flag blocks insertion even when fine aligned
    res_nosensor = ctrl.compute_safe_action(
        step_idx=50,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.50, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
        contact_sensor_valid=False,
    )
    assert res_nosensor.insertion_allowed is False
    assert res_nosensor.descent_gate_active is True

    # contact_sensor_valid=True with contact_force_n=None must STILL block insertion
    res_none_force = ctrl.compute_safe_action(
        step_idx=50,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.50, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=None,
        action_scale=0.015,
        contact_sensor_valid=True,
    )
    assert res_none_force.insertion_allowed is False
    assert res_none_force.descent_gate_active is True
    assert res_none_force.descent_gate_reason == "contact_sensor_invalid"

    # contact_sensor_valid=True with NaN or malformed force must block insertion
    res_nan_force = ctrl.compute_safe_action(
        step_idx=50,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.50, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.array([0.0, np.nan, 0.0], dtype=np.float32),
        action_scale=0.015,
        contact_sensor_valid=True,
    )
    assert res_nan_force.insertion_allowed is False
    assert res_nan_force.descent_gate_active is True

    res_bad_shape = ctrl.compute_safe_action(
        step_idx=50,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.50, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.array([0.0, 0.0], dtype=np.float32),
        action_scale=0.015,
        contact_sensor_valid=True,
    )
    assert res_bad_shape.insertion_allowed is False
    assert res_bad_shape.descent_gate_active is True


def test_08b_fine_alignment_above_hover_with_contact_blocks_insertion() -> None:
    """Contact above the safe hover plane must NOT bypass hover gating into insertion."""
    ctrl = FrankaPegInHoleController()
    ctrl.reset(802)
    res = ctrl.compute_safe_action(
        step_idx=30,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.5001, 0.0, 0.080], dtype=np.float32),  # well above hover (0.043)
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.array([0.0, 0.0, 2.0], dtype=np.float32),
        action_scale=0.015,
        contact_sensor_valid=True,
    )
    assert res.insertion_allowed is False
    assert res.controller_state == "SAFE_HOVER"
    assert res.descent_gate_active is True


def test_09_excessive_contact_force_triggers_recovery_and_no_false_insertion() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(9)
    res = ctrl.compute_safe_action(
        step_idx=90,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.50, 0.0, 0.030], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32), hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.array([0.0, 0.0, 33.0], dtype=np.float32),
        action_scale=0.015,
    )
    assert res.task_stage == "recovery"
    assert res.controller_state == "RECOVERY"
    assert res.commanded_cartesian_delta_m[2] > 0.0
    assert res.insertion_allowed is False

    # Outcome evaluation must also reject outside-hole depth (71.5 mm off-center)
    success, reason, _, _ = evaluate_episode_outcome(
        obj_pos_history=[np.array([0.51, -0.07, 0.031], dtype=np.float32)],
        peg_tip_pos_history=[np.array([0.508, -0.071, 0.002], dtype=np.float32)],
        hole_center_xyz=HOLE_XYZ,
        hole_depth_m=0.035,
        clearance_m=0.00045,
        contact_forces=[np.array([0.0, 0.0, 33.0], dtype=np.float32)],
    )
    assert success is False
    assert reason == "high_contact_jam"


def test_10_deterministic_250_step_sequence_aligns_before_descent() -> None:
    """Deterministic synthetic controller rollout (advances peg tip via commanded Cartesian deltas;
    verifies controller state-machine ordering and joint limits, not live Isaac Sim physics)."""
    ctrl = FrankaPegInHoleController()
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD.copy()
    dt = 0.01
    tip = np.array([0.340, 0.020, 0.200], dtype=np.float32)

    states_seen = []
    prev_dq = np.zeros(7, dtype=np.float32)
    tip_vel = np.zeros(3, dtype=np.float32)
    for step_idx in range(250):
        res = ctrl.compute_safe_action(
            step_idx=step_idx,
            num_steps=250,
            q_curr=q,
            peg_tip_pos_m=tip,
            peg_tip_velocity_m_s=tip_vel, hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.015,
            dt_s=dt,
            contact_sensor_valid=True,
        )
        assert not res.rejected
        assert bool(np.isfinite(res.q_target).all())
        dq = (res.q_target - q) / dt
        assert bool(np.all(np.abs(dq) <= FRANKA_MAX_JOINT_VEL_RAD_S + 1e-4))
        ddq = (dq - prev_dq) / dt
        assert bool(np.all(np.abs(ddq) <= FRANKA_MAX_JOINT_ACC_RAD_S2 + 1e-2))
        prev_dq = dq

        # Verify no downward Z motion when outside coarse threshold
        if res.radial_alignment_error_m is not None and res.radial_alignment_error_m > res.coarse_alignment_threshold_m:
            assert res.commanded_cartesian_delta_m[2] >= 0.0
            assert res.insertion_allowed is False

        states_seen.append(res.controller_state)
        q = res.q_target.copy()
        delta = np.array(res.commanded_cartesian_delta_m, dtype=np.float32)
        tip_vel = delta / dt
        tip = tip + delta

    assert "XY_APPROACH" in states_seen
    assert "SAFE_HOVER" in states_seen
    assert "INSERTION" in states_seen
    assert states_seen.index("XY_APPROACH") < states_seen.index("SAFE_HOVER") < states_seen.index("INSERTION")
    assert tip[2] < 0.035  # entered hole only after alignment
