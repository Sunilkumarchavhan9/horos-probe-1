"""Deterministic regression tests for FrankaPegInHoleController direction, Jacobian, and DLS IK."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.franka_peginhole_controller import (  # noqa: E402
    FRANKA_HOME_Q_RAD,
    FrankaPegInHoleController,
    NOMINAL_HOLE_CENTER_XY,
    compute_dls_ik_step,
    compute_franka_7dof_fk_and_jacobian,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)


def test_jacobian_matches_central_finite_differences() -> None:
    q = FRANKA_HOME_Q_RAD.copy()
    p0, J = compute_franka_7dof_fk_and_jacobian(q)
    assert p0.shape == (3,)
    assert J.shape == (3, 7)

    eps = 1e-4
    J_cd = np.zeros((3, 7), dtype=np.float64)
    for j in range(7):
        qp = q.astype(np.float64).copy()
        qm = q.astype(np.float64).copy()
        qp[j] += eps
        qm[j] -= eps
        pp, _ = compute_franka_7dof_fk_and_jacobian(qp)
        pm, _ = compute_franka_7dof_fk_and_jacobian(qm)
        J_cd[:, j] = (pp - pm) / (2.0 * eps)

    assert np.allclose(J, J_cd, atol=1e-3)


def test_positive_and_negative_x_target_displacement_preserve_cartesian_direction() -> None:
    p_home, J_home = compute_franka_7dof_fk_and_jacobian(FRANKA_HOME_Q_RAD)
    ctrl = FrankaPegInHoleController()

    # Positive X target (+0.50 m > 0.337 m): gross misalignment -> XY_APPROACH, zero downward Z
    ctrl.reset(1)
    res_pos = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=200,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=p_home,
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=(0.50, 0.0, 0.035),
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
        dt_s=0.01,
    )
    assert not res_pos.rejected
    dx_pos = J_home @ (res_pos.q_target - FRANKA_HOME_Q_RAD)
    assert dx_pos[0] > 0.0, f"Expected +X motion toward 0.50m, got {dx_pos}"
    assert res_pos.commanded_cartesian_delta_m[2] == 0.0

    # Negative X target (+0.20 m < 0.337 m): gross misalignment -> XY_APPROACH, zero downward Z
    ctrl.reset(2)
    res_neg = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=200,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=p_home,
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=(0.20, 0.0, 0.035),
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
        dt_s=0.01,
    )
    assert not res_neg.rejected
    dx_neg = J_home @ (res_neg.q_target - FRANKA_HOME_Q_RAD)
    assert dx_neg[0] < 0.0, f"Expected -X motion toward 0.20m, got {dx_neg}"
    assert res_neg.commanded_cartesian_delta_m[2] == 0.0


def test_dls_ik_numerical_stability_and_singularity_rejection() -> None:
    _, J = compute_franka_7dof_fk_and_jacobian(FRANKA_HOME_Q_RAD)
    dq, min_sv, rej = compute_dls_ik_step(J, np.array([0.004, 0.0, -0.005]), damping=0.05)
    assert rej is None and dq is not None and min_sv > 0.05
    # Forward linearized check: J @ dq agrees closely with desired dx_ee
    assert np.dot(J @ dq, np.array([0.004, 0.0, -0.005])) > 0.0

    # Singular Jacobian rejected explicitly
    J_sing = np.zeros((3, 7), dtype=np.float64)
    dq_s, min_sv_s, rej_s = compute_dls_ik_step(J_sing, np.array([0.01, 0.0, 0.0]))
    assert dq_s is None and min_sv_s == 0.0 and rej_s is not None and "singular" in rej_s


def test_deterministic_kinematic_rollout_converges_toward_hole_xy() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD.copy()
    hole_xyz = (NOMINAL_HOLE_CENTER_XY[0], NOMINAL_HOLE_CENTER_XY[1], 0.035)

    p_init, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
    err_init = float(np.hypot(p_init[0] - hole_xyz[0], p_init[1] - hole_xyz[1]))

    p_prev = p_init.copy()
    for step_idx in range(150):
        p_curr, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
        v_curr = ((p_curr - p_prev) / 0.01).astype(np.float32)
        res = ctrl.compute_safe_action(
            step_idx=step_idx,
            num_steps=150,
            q_curr=q,
            peg_tip_pos_m=p_curr,
            peg_tip_velocity_m_s=v_curr,
            hole_center_xyz=hole_xyz,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.015,
            dt_s=0.01,
        )
        assert not res.rejected
        p_prev = p_curr
        q = res.q_target.copy()

    p_final, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
    err_final = float(np.hypot(p_final[0] - hole_xyz[0], p_final[1] - hole_xyz[1]))
    assert p_final[0] > p_init[0], f"Expected +X progress toward 0.50m, got {p_init[0]:.4f} -> {p_final[0]:.4f}"
    assert err_final < 0.01, f"Expected convergence within 1 cm of hole XY, got err_final={err_final:.4f}m"
