import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FrankaPegInHoleController,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)


def _simulate_xy_plant(
    *,
    kp_xy_vel_s1: float,
    kv_xy_damp: float,
    xy_acceleration_limit_m_s2: float,
    num_steps: int = 250,
    tau_v: float = 0.06,
) -> dict:
    """Deterministic 2nd-order XY plant with 60 ms actuator lag for comparing remediation options."""
    ctrl = FrankaPegInHoleController(
        kp_xy_vel_s1=kp_xy_vel_s1,
        kv_xy_damp=kv_xy_damp,
        xy_acceleration_limit_m_s2=xy_acceleration_limit_m_s2,
    )
    ctrl.reset(3402026)
    dt = 0.01
    pos = np.array([0.3406, 0.0, 0.2004], dtype=np.float64)
    vel = np.zeros(3, dtype=np.float64)
    hole = (0.500, 0.000, 0.035)
    min_err_mm = float("inf")
    peak_y_mm = 0.0
    frames_within_4mm = 0

    for k in range(num_steps):
        res = ctrl.compute_safe_action(
            step_idx=k,
            num_steps=num_steps,
            q_curr=FRANKA_HOME_Q_RAD.copy(),
            peg_tip_pos_m=pos.astype(np.float32),
            peg_tip_velocity_m_s=vel.astype(np.float32),
            hole_center_xyz=hole,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.01,
            dt_s=dt,
            contact_sensor_valid=True,
        )
        v_cmd = np.array([res.xy_velocity_command_m_s[0], res.xy_velocity_command_m_s[1], 0.0], dtype=np.float64)
        vel = vel + (dt / tau_v) * (v_cmd - vel)
        pos = pos + vel * dt
        err_mm = float(np.hypot(pos[0] - hole[0], pos[1] - hole[1]) * 1000.0)
        min_err_mm = min(min_err_mm, err_mm)
        peak_y_mm = max(peak_y_mm, abs(float(pos[1]) * 1000.0))
        if err_mm <= 4.0:
            frames_within_4mm += 1

    final_err_mm = float(np.hypot(pos[0] - hole[0], pos[1] - hole[1]) * 1000.0)
    return {
        "min_err_mm": min_err_mm,
        "final_err_mm": final_err_mm,
        "peak_y_mm": peak_y_mm,
        "steps_within_4mm": frames_within_4mm,
    }


def test_independent_fd_jacobian_on_smooth_trajectory():
    """Verify J_tip @ dq matches independent central finite differences of FK tip positions."""
    dt = 0.01
    t = np.arange(0.0, 0.50, dt)
    q_traj = np.array([FRANKA_HOME_Q_RAD + 0.08 * np.sin(2.0 * np.pi * 0.8 * ti + np.arange(7) * 0.3) for ti in t])
    dq_traj = np.array([0.08 * 2.0 * np.pi * 0.8 * np.cos(2.0 * np.pi * 0.8 * ti + np.arange(7) * 0.3) for ti in t])
    tip_fk = np.array([compute_franka_7dof_peg_tip_fk_and_jacobian(qi)[0] for qi in q_traj])
    v_fd = np.gradient(tip_fk, dt, axis=0)
    residuals = []
    for i in range(1, len(t) - 1):
        _, j_tip = compute_franka_7dof_peg_tip_fk_and_jacobian(q_traj[i])
        residuals.append(float(np.linalg.norm(j_tip @ dq_traj[i] - v_fd[i])))
    assert float(np.mean(residuals)) < 1e-3
    assert float(np.max(residuals)) < 2e-3


def test_q_ref_lag_clamp_enforced_post_step():
    """Verify _q_ref is clamped to q_curr +/- q_ref_lag_limit_rad before adding dq_cmd * dt_s."""
    ctrl = FrankaPegInHoleController(q_ref_lag_limit_rad=0.03)
    ctrl.reset(0)
    q = FRANKA_HOME_Q_RAD.copy()
    ctrl._q_ref = q + 0.045  # simulate > 0.03 pre-clamp lag
    res = ctrl.compute_safe_action(
        step_idx=1,
        num_steps=250,
        q_curr=q,
        peg_tip_pos_m=np.array([0.34, 0.0, 0.20], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=(0.50, 0.0, 0.035),
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert res.q_ref_lag_max_rad <= 0.03 + 1e-6  # post-clamp measurement
    # Post-clamp base _q_ref + dq_cmd*dt_s stays bounded near 0.03 + max_step
    assert float(np.max(np.abs(res.q_target - q))) <= 0.035


def test_remediation_option_critical_damping_improves_settling():
    """Verify higher damping + moderate kp settles cleanly below 4 mm on 2nd-order lagged plant."""
    baseline = _simulate_xy_plant(kp_xy_vel_s1=7.5, kv_xy_damp=0.35, xy_acceleration_limit_m_s2=3.5)
    damped = _simulate_xy_plant(kp_xy_vel_s1=4.0, kv_xy_damp=0.75, xy_acceleration_limit_m_s2=3.5)
    assert damped["final_err_mm"] < 4.0
    assert damped["steps_within_4mm"] > 0
    assert damped["peak_y_mm"] <= baseline["peak_y_mm"] + 1e-6


def test_frozen_safety_thresholds_preserved():
    """Ensure safety thresholds remain unchanged."""
    ctrl = FrankaPegInHoleController()
    assert np.isclose(ctrl.hole_radius_m, 0.01045)
    assert np.isclose(ctrl.peg_radius_m, 0.010)
    assert np.isclose(ctrl.available_radial_clearance_m, 0.00045)
    assert np.isclose(ctrl.coarse_alignment_threshold_m, 0.004)
    assert np.isclose(ctrl.fine_alignment_threshold_m, 0.0002925)
    assert np.isclose(ctrl.hover_clearance_m, 0.008)
