"""Smoke-14 regression tests:
- Independent central-difference numerical peg-tip Jacobian oracle vs analytical peg-tip Jacobian
- All 7 Franka arm joints across multiple valid configurations including wrist rotations
- Wrist-induced lateral peg-tip velocity & displacement agreement with FK
- Exact SAFE_HOVER (4.00 mm) and FINE_ALIGNMENT (0.2925 mm) boundary gates
- Smoke-13 Y-axis divergence regression (peg-tip Jacobian vs link8 Jacobian)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.franka_peginhole_controller import (  # noqa: E402
    DEFAULT_PEG_TIP_OFFSET_LOCAL_M,
    FRANKA_HOME_Q_RAD,
    FrankaPegInHoleController,
    compute_franka_7dof_fk_and_jacobian,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)

HOLE_XYZ = (0.50, 0.0, 0.035)


def _numerical_peg_tip_jacobian(q: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    J_num = np.zeros((3, 7), dtype=np.float64)
    q0 = np.asarray(q, dtype=np.float64).reshape(7)
    for j in range(7):
        qp = q0.copy()
        qm = q0.copy()
        qp[j] += eps
        qm[j] -= eps
        p_plus, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(qp)
        p_minus, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(qm)
        J_num[:, j] = (p_plus.astype(np.float64) - p_minus.astype(np.float64)) / (2.0 * eps)
    return J_num


def test_analytical_vs_central_diff_peg_tip_jacobian_all_7_joints_multiple_configs() -> None:
    configs = [
        FRANKA_HOME_Q_RAD,
        FRANKA_HOME_Q_RAD + np.array([0.2, -0.15, 0.1, 0.25, -0.3, 0.2, 0.4], dtype=np.float32),
        FRANKA_HOME_Q_RAD + np.array([-0.25, 0.1, -0.2, -0.15, 0.4, -0.25, -0.5], dtype=np.float32),
    ]
    for q in configs:
        _, J_ana = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
        J_num = _numerical_peg_tip_jacobian(q)
        assert J_ana.shape == (3, 7)
        assert np.allclose(J_ana, J_num, atol=2e-4)


def test_wrist_rotation_induces_lateral_peg_tip_motion_not_captured_by_link8() -> None:
    q = FRANKA_HOME_Q_RAD.copy()
    p_tip0, J_tip = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
    _, J_link8 = compute_franka_7dof_fk_and_jacobian(q)

    # Rotate wrist joint q[4] (forearm roll) and q[5] (wrist pitch)
    dq = np.array([0.0, 0.0, 0.0, 0.0, 0.005, -0.004, 0.0], dtype=np.float32)
    p_tip1, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q + dq)
    actual_dp = p_tip1 - p_tip0
    pred_dp_tip = J_tip @ dq
    pred_dp_link8 = J_link8 @ dq

    assert np.linalg.norm(actual_dp[:2]) > 0.0005  # genuine lateral tip motion > 0.5 mm
    assert np.allclose(pred_dp_tip, actual_dp, atol=2e-5)
    assert np.linalg.norm(pred_dp_link8 - actual_dp) > np.linalg.norm(pred_dp_tip - actual_dp) * 5.0


def test_controller_uses_peg_tip_jacobian_and_matches_fk_displacement() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(1)
    q = FRANKA_HOME_Q_RAD.copy()
    p_tip0, J_tip = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
    res = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=250,
        q_curr=q,
        peg_tip_pos_m=p_tip0,
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
        dt_s=0.01,
    )
    assert not res.rejected
    p_tip1, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(res.q_target)
    dp_fk = p_tip1 - p_tip0
    dp_jtip = J_tip @ (res.q_target - q)
    assert np.allclose(dp_jtip, dp_fk, atol=1e-4)
    assert dp_fk[0] > 0.0


def test_safe_hover_and_fine_alignment_exact_boundaries() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(2)

    # 4.29 mm radial error (Smoke-13 frame 30) MUST stay in XY_APPROACH, NOT SAFE_HOVER
    res_429 = ctrl.compute_safe_action(
        step_idx=30,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.4999, -0.004289, 0.1791], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert res_429.radial_alignment_error_m is not None and res_429.radial_alignment_error_m > 0.004
    assert res_429.controller_state == "XY_APPROACH"
    assert res_429.commanded_cartesian_delta_m[2] == 0.0

    # 3.99 mm radial error enters SAFE_HOVER (above hover plane), NOT INSERTION
    res_399 = ctrl.compute_safe_action(
        step_idx=31,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.500, -0.00399, 0.100], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert res_399.controller_state == "SAFE_HOVER"
    assert res_399.insertion_allowed is False

    # 0.30 mm (> 0.2925 mm fine threshold) at hover plane stays in FINE_ALIGNMENT
    res_30 = ctrl.compute_safe_action(
        step_idx=50,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.5003, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert res_30.controller_state == "FINE_ALIGNMENT"
    assert res_30.insertion_allowed is False
    assert res_30.commanded_cartesian_delta_m[2] == 0.0

    # 0.20 mm (<= 0.2925 mm) at hover plane with valid sensor opens INSERTION
    res_20 = ctrl.compute_safe_action(
        step_idx=51,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.5002, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
        contact_sensor_valid=True,
    )
    assert res_20.controller_state == "INSERTION"
    assert res_20.insertion_allowed is True


def test_default_peg_tip_offset_matches_attachment_plus_half_length() -> None:
    assert abs(DEFAULT_PEG_TIP_OFFSET_LOCAL_M[2] - (0.1334 + 0.0300)) < 1e-6
