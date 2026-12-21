import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FRANKA_MAX_JOINT_ACC_RAD_S2,
    FRANKA_MAX_JOINT_VEL_RAD_S,
    FrankaPegInHoleController,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)

HOLE_XYZ = (0.500, 0.000, 0.035)


def test_nullspace_projector_orthogonality_and_idempotence() -> None:
    configs = [
        FRANKA_HOME_Q_RAD.copy(),
        FRANKA_HOME_Q_RAD + np.array([0.2, -0.15, 0.25, -0.1, -0.2, 0.15, 0.3], dtype=np.float32),
        FRANKA_HOME_Q_RAD + np.array([-0.3, 0.1, -0.2, 0.25, 0.3, -0.2, -0.25], dtype=np.float32),
    ]
    for q in configs:
        _, j_tip = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
        j64 = j_tip.astype(np.float64)
        j_pinv = np.linalg.pinv(j64, rcond=1e-4)
        n_proj = np.eye(7, dtype=np.float64) - j_pinv @ j64
        assert np.allclose(n_proj, n_proj.T, atol=1e-10)
        assert np.allclose(n_proj @ n_proj, n_proj, atol=1e-10)
        dq_null = n_proj @ (1.5 * (FRANKA_HOME_Q_RAD.astype(np.float64) - q.astype(np.float64)) * 0.01)
        assert float(np.linalg.norm(j64 @ dq_null)) < 1e-12


def test_nullspace_near_singular_jacobian_stays_finite_and_bounded() -> None:
    ctrl = FrankaPegInHoleController(nullspace_posture_gain_s1=1.5)
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD + np.array([0.25, -0.2, 0.25, 0.0, -0.2, 0.2, 0.3], dtype=np.float32)
    j_sing = np.zeros((3, 7), dtype=np.float32)
    j_sing[0, 0] = 0.5
    j_sing[1, 1] = 0.5
    j_sing[2, 2] = 1e-3  # near-singular vertical axis

    res = ctrl.compute_safe_action(
        step_idx=1,
        num_steps=250,
        q_curr=q,
        peg_tip_pos_m=np.array([0.45, 0.02, 0.18], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        jacobian=j_sing,
        contact_sensor_valid=True,
    )
    assert bool(np.isfinite(res.q_target).all())
    assert bool(np.all(res.q_target >= FRANKA_JOINT_LOWER_RAD))
    assert bool(np.all(res.q_target <= FRANKA_JOINT_UPPER_RAD))
    assert res.q_ref_lag_max_rad <= 0.03 + 1e-6


def test_nullspace_cannot_bypass_joint_limits_or_lag_clamp() -> None:
    ctrl = FrankaPegInHoleController(nullspace_posture_gain_s1=1.5, q_ref_lag_limit_rad=0.03)
    ctrl.reset(3402026)
    # Place q near upper/lower bounds with large posture error toward home
    q = np.clip(
        FRANKA_HOME_Q_RAD + np.array([0.8, -0.8, 0.8, 0.5, -0.8, 0.6, 0.8], dtype=np.float32),
        FRANKA_JOINT_LOWER_RAD + 0.01,
        FRANKA_JOINT_UPPER_RAD - 0.01,
    ).astype(np.float32)
    prev_dq = np.zeros(7, dtype=np.float32)
    dt = 0.01
    for step_idx in range(15):
        q_ref_base = q if ctrl._q_ref is None else (q + np.clip(ctrl._q_ref - q, -0.03, 0.03)).astype(np.float32)
        res = ctrl.compute_safe_action(
            step_idx=step_idx,
            num_steps=250,
            q_curr=q,
            peg_tip_pos_m=np.array([0.3406, 0.0, 0.2004], dtype=np.float32),
            peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.01,
            dt_s=dt,
            contact_sensor_valid=True,
        )
        assert not res.rejected
        assert bool(np.all(res.q_target >= FRANKA_JOINT_LOWER_RAD))
        assert bool(np.all(res.q_target <= FRANKA_JOINT_UPPER_RAD))
        assert res.q_ref_lag_max_rad <= 0.03 + 1e-6
        dq_cmd_eff = (res.q_target - q_ref_base) / dt
        assert bool(np.all(np.abs(dq_cmd_eff) <= FRANKA_MAX_JOINT_VEL_RAD_S + 1e-3))
        assert bool(np.all(np.abs((dq_cmd_eff - prev_dq) / dt) <= FRANKA_MAX_JOINT_ACC_RAD_S2 + 1e-1))
        prev_dq = dq_cmd_eff
        q = (q + 0.4 * (res.q_target - q)).astype(np.float32)


def test_nullspace_disabled_on_terminal_and_preserves_insertion_gate() -> None:
    ctrl = FrankaPegInHoleController(nullspace_posture_gain_s1=1.5)
    ctrl.reset(0)
    q_drifted = FRANKA_HOME_Q_RAD + np.array([0.1, -0.1, 0.1, -0.1, 0.1, -0.1, 0.1], dtype=np.float32)
    res_term = ctrl.compute_safe_action(
        step_idx=249,
        num_steps=250,
        q_curr=q_drifted,
        peg_tip_pos_m=np.array([0.5001, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert res_term.controller_state == "TERMINAL"
    assert res_term.insertion_allowed is False
    assert np.allclose(res_term.q_target, np.clip(q_drifted, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD), atol=1e-6)

    # Misaligned / invalid sensor cannot bypass insertion gate even with nullspace enabled
    res_no_sensor = ctrl.compute_safe_action(
        step_idx=10,
        num_steps=250,
        q_curr=q_drifted,
        peg_tip_pos_m=np.array([0.5001, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=None,
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=False,
    )
    assert res_no_sensor.insertion_allowed is False
    assert res_no_sensor.controller_state == "FINE_ALIGNMENT"
