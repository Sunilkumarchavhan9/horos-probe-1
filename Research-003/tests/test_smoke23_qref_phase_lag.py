import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FrankaPegInHoleController,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)

HOLE_XYZ = (0.500, 0.000, 0.035)


def _sim_lateral_pd_lag_plant(q_ref_braking_decay: float, *, num_steps: int = 400) -> dict:
    ctrl = FrankaPegInHoleController(q_ref_braking_decay=q_ref_braking_decay)
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD.copy().astype(np.float64)
    q[0] += 0.09  # ~33 mm lateral offset matching Smoke-22 overshoot peak
    dq = np.zeros(7, dtype=np.float64)
    dt = 0.01
    sdt = dt / 4.0
    ey_hist: list[float] = []
    err_hist: list[float] = []
    max_lag = 0.0
    max_a = 0.0
    max_step_jump = 0.0
    prev_qt = q.copy()

    for k in range(num_steps):
        tip, jac = compute_franka_7dof_peg_tip_fk_and_jacobian(q.astype(np.float32))
        v_tip = jac.astype(np.float64) @ dq
        res = ctrl.compute_safe_action(
            step_idx=k,
            num_steps=num_steps,
            q_curr=q.astype(np.float32),
            peg_tip_pos_m=tip.astype(np.float32),
            peg_tip_velocity_m_s=v_tip.astype(np.float32),
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.01,
            dt_s=dt,
            contact_sensor_valid=True,
        )
        qt = res.q_target.astype(np.float64)
        max_lag = max(max_lag, float(res.q_ref_lag_max_rad))
        ac = res.xy_acceleration_command_m_s2 or (0.0, 0.0)
        max_a = max(max_a, float(np.hypot(ac[0], ac[1])))
        if k > 0:
            max_step_jump = max(max_step_jump, float(np.max(np.abs(qt - prev_qt))))
        prev_qt = qt.copy()
        for _ in range(4):
            dq = dq + (18.0 * (qt - q) - 2.6 * dq) * sdt
            q = np.clip(q + dq * sdt, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)
        tn, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q.astype(np.float32))
        ey_hist.append(float(-tn[1]) * 1000.0)
        err_hist.append(float(np.hypot(0.5 - tn[0], -tn[1])) * 1000.0)

    raw_peaks = [
        (i, ey_hist[i])
        for i in range(1, len(ey_hist) - 1)
        if abs(ey_hist[i]) > 1.0 and abs(ey_hist[i]) >= abs(ey_hist[i - 1]) and abs(ey_hist[i]) >= abs(ey_hist[i + 1])
    ]
    peaks: list[tuple[int, float]] = []
    for p in raw_peaks:
        if not peaks or p[0] - peaks[-1][0] > 20:
            peaks.append(p)
    return {
        "min_mm": min(err_hist),
        "final_mm": err_hist[-1],
        "peaks": peaks,
        "max_lag_rad": max_lag,
        "max_a": max_a,
        "max_step_jump": max_step_jump,
    }


def test_qref_braking_decay_turns_growing_limit_cycle_into_decaying_convergence() -> None:
    base = _sim_lateral_pd_lag_plant(q_ref_braking_decay=1.0)
    fixed = _sim_lateral_pd_lag_plant(q_ref_braking_decay=0.80)

    # Baseline genuinely exhibits a growing limit cycle
    assert len(base["peaks"]) >= 2
    assert abs(base["peaks"][1][1]) > abs(base["peaks"][0][1])

    # Braking-aware q_ref decay produces strictly decaying Y overshoot peaks
    assert fixed["final_mm"] < base["final_mm"]
    assert fixed["min_mm"] < 0.2925
    assert len(fixed["peaks"]) >= 2
    assert abs(fixed["peaks"][1][1]) < abs(fixed["peaks"][0][1])
    assert fixed["max_lag_rad"] <= 0.03 + 1e-6
    assert fixed["max_a"] <= 3.5 + 1e-3
    assert fixed["max_step_jump"] < 0.025


def test_qref_braking_decay_not_applied_during_acceleration() -> None:
    ctrl = FrankaPegInHoleController(q_ref_braking_decay=0.80)
    ctrl.reset(0)
    q = FRANKA_HOME_Q_RAD.copy()
    ctrl._q_ref = q + 0.020
    res = ctrl.compute_safe_action(
        step_idx=1,
        num_steps=400,
        q_curr=q,
        peg_tip_pos_m=np.array([0.3406, 0.0, 0.2004], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.05, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    # Accelerating toward target -> q_ref lag is NOT attenuated
    assert res.q_ref_lag_max_rad >= 0.019


def test_smoke23_frozen_invariants_preserved() -> None:
    ctrl = FrankaPegInHoleController()
    assert ctrl.kp_xy_vel_s1 == 7.5
    assert ctrl.kv_xy_damp == 0.35
    assert ctrl.nullspace_posture_gain_s1 == 1.5
    assert ctrl.enable_sign_aware_braking is True
    assert ctrl.hover_max_lateral_speed_m_s == 0.03
    assert ctrl.xy_acceleration_limit_m_s2 == 3.5
    assert ctrl.xy_speed_limit_m_s == 0.22
    assert ctrl.q_ref_lag_limit_rad == 0.03
    assert ctrl.q_ref_braking_decay == 0.80
