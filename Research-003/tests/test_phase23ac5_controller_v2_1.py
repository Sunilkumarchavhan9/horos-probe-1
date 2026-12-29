"""Offline regression tests for Phase 2.3AC.5 controller v2.1."""

from __future__ import annotations

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)
from probe1_3d.franka_peginhole_controller_v2_1 import (
    CONTROLLER_V2_1_VERSION,
    FrankaPegInHoleControllerV21,
)

HOLE_XYZ = (0.4926, -0.01173, 0.035)


def test_v21_q_ref_lag_bounded_and_full_approach_margin() -> None:
    ctrl = FrankaPegInHoleControllerV21()
    ctrl.reset(seed=3402027)
    q = FRANKA_HOME_Q_RAD.copy()
    tip_prev, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
    min_low = 999.0
    min_up = 999.0
    for s in range(250):
        tip, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
        vel = (tip - tip_prev) / 0.01 if s > 0 else np.zeros(3, dtype=np.float32)
        res = ctrl.compute_safe_action(
            step_idx=s, num_steps=400, q_curr=q, hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32), dt_s=0.01,
            peg_tip_pos_m=tip, peg_tip_velocity_m_s=vel,
        )
        assert not res.rejected
        assert res.controller_version == CONTROLLER_V2_1_VERSION
        assert res.q_ref_lag_max_rad <= ctrl.q_ref_lag_limit_rad + 1e-6
        q = res.q_target.copy()
        min_low = min(min_low, float(np.min(q - FRANKA_JOINT_LOWER_RAD)))
        min_up = min(min_up, float(np.min(FRANKA_JOINT_UPPER_RAD - q)))
        tip_prev = tip
    assert min_low > 0.15
    assert min_up > 0.50


def test_v21_j4_lower_limit_repulsion_activates() -> None:
    ctrl = FrankaPegInHoleControllerV21()
    ctrl.reset(seed=3402027)
    q_near_j4 = FRANKA_HOME_Q_RAD.copy()
    q_near_j4[3] = float(FRANKA_JOINT_LOWER_RAD[3]) + 0.02
    tip, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q_near_j4)
    res = ctrl.compute_safe_action(
        step_idx=0, num_steps=400, q_curr=q_near_j4, hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32), dt_s=0.01,
        peg_tip_pos_m=tip, peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
    )
    assert not res.rejected
    assert res.joint_limit_repulsion_active is True
    assert float(res.q_target[3]) >= float(FRANKA_JOINT_LOWER_RAD[3])


def test_v21_aborts_on_persistent_radial_divergence() -> None:
    ctrl = FrankaPegInHoleControllerV21(max_divergence_m=0.10)
    ctrl.reset(seed=3402027)
    # Initial position at x=0.339 m (~0.154 m from hole)
    r0 = ctrl.compute_safe_action(
        step_idx=0, num_steps=400, q_curr=FRANKA_HOME_Q_RAD, hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32), dt_s=0.01,
        peg_tip_pos_m=np.array([0.3394, 0.0, 0.1994], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
    )
    assert not r0.rejected
    # Exact live Phase 2.3AC.4 backward drift state (x=0.120 m, ~0.372 m from hole) -> must abort!
    r_div = ctrl.compute_safe_action(
        step_idx=171, num_steps=400, q_curr=FRANKA_HOME_Q_RAD, hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32), dt_s=0.01,
        peg_tip_pos_m=np.array([0.12015, -0.0011, 0.03828], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
    )
    assert r_div.rejected is True
    assert "radial_divergence_exceeded" in str(r_div.rejection_reason)


def test_v21_invalid_feedback_and_altitude_safety_lift() -> None:
    ctrl = FrankaPegInHoleControllerV21()
    r_bad = ctrl.compute_safe_action(
        step_idx=0, num_steps=400, q_curr=FRANKA_HOME_Q_RAD, hole_center_xyz=HOLE_XYZ,
        contact_force_n=None, peg_tip_pos_m=None, peg_tip_velocity_m_s=None,
    )
    assert r_bad.rejected is True
    assert r_bad.controller_state == "FAIL_CLOSED"

    r_lift = ctrl.compute_safe_action(
        step_idx=10, num_steps=400, q_curr=FRANKA_HOME_Q_RAD, hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32), dt_s=0.01,
        peg_tip_pos_m=np.array([0.4615, -0.0107, 0.036], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
    )
    assert r_lift.task_stage == "recovery"
    assert r_lift.controller_state == "ALTITUDE_SAFETY_LIFT"
    assert r_lift.commanded_cartesian_delta_m[2] > 0.0
