import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FrankaPegInHoleController,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)

HOLE_XYZ = (0.500, 0.000, 0.035)


def run_offline_rollout(
    *,
    kp_xy_vel_s1: float,
    kv_xy_damp: float,
    init_xy: tuple[float, float],
    init_vel_xy: tuple[float, float] = (0.0, 0.0),
    num_steps: int = 250,
    tau_v: float = 0.06,
    noise_std_pos: float = 0.0,
    noise_std_vel: float = 0.0,
    impulse_step: int | None = None,
    impulse_dv_xy: tuple[float, float] = (0.0, 0.0),
    seed: int = 3402026,
) -> dict:
    """Deterministic 2nd-order lagged XY rollout for controlled baseline vs Rank-1 comparison."""
    rng = np.random.default_rng(seed)
    ctrl = FrankaPegInHoleController(
        kp_xy_vel_s1=kp_xy_vel_s1,
        kv_xy_damp=kv_xy_damp,
        xy_acceleration_limit_m_s2=3.5,
    )
    ctrl.reset(seed)
    dt = 0.01
    pos = np.array([init_xy[0], init_xy[1], 0.2004], dtype=np.float64)
    vel = np.array([init_vel_xy[0], init_vel_xy[1], 0.0], dtype=np.float64)
    hole_xy = np.array([HOLE_XYZ[0], HOLE_XYZ[1]], dtype=np.float64)

    errs_mm: list[float] = []
    signed_x_mm: list[float] = []
    signed_y_mm: list[float] = []
    vy_hist: list[float] = []
    v_track_errs: list[float] = []
    accel_sat_steps = 0
    max_lag_rad = 0.0
    prev_vy_sign = 0
    y_reversals = 0

    for k in range(num_steps):
        if impulse_step is not None and k == impulse_step:
            vel[0] += impulse_dv_xy[0]
            vel[1] += impulse_dv_xy[1]

        pos_obs = pos.copy()
        vel_obs = vel.copy()
        if noise_std_pos > 0.0:
            pos_obs[:2] += rng.normal(0.0, noise_std_pos, size=2)
        if noise_std_vel > 0.0:
            vel_obs[:2] += rng.normal(0.0, noise_std_vel, size=2)

        res = ctrl.compute_safe_action(
            step_idx=k,
            num_steps=num_steps,
            q_curr=FRANKA_HOME_Q_RAD.copy(),
            peg_tip_pos_m=pos_obs.astype(np.float32),
            peg_tip_velocity_m_s=vel_obs.astype(np.float32),
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.01,
            dt_s=dt,
            contact_sensor_valid=True,
        )
        max_lag_rad = max(max_lag_rad, float(res.q_ref_lag_max_rad))
        a_cmd = res.xy_acceleration_command_m_s2 or (0.0, 0.0)
        if float(np.hypot(a_cmd[0], a_cmd[1])) >= 3.499:
            accel_sat_steps += 1
        v_cmd = np.array([res.xy_velocity_command_m_s[0], res.xy_velocity_command_m_s[1], 0.0], dtype=np.float64)
        v_track_errs.append(float(np.linalg.norm(v_cmd[:2] - vel[:2])))
        vel = vel + (dt / tau_v) * (v_cmd - vel)
        pos = pos + vel * dt

        ex = float(HOLE_XYZ[0] - pos[0]) * 1000.0
        ey = float(HOLE_XYZ[1] - pos[1]) * 1000.0
        signed_x_mm.append(ex)
        signed_y_mm.append(ey)
        errs_mm.append(float(np.hypot(ex, ey)))
        vy_hist.append(float(vel[1]))
        if abs(vel[1]) > 0.005:
            s = 1 if vel[1] > 0.0 else -1
            if prev_vy_sign != 0 and s != prev_vy_sign:
                y_reversals += 1
            prev_vy_sign = s

    def _sustained_time_s(thresh_mm: float, hold_steps: int = 20) -> float | None:
        if len(errs_mm) < hold_steps or not all(e <= thresh_mm for e in errs_mm[-hold_steps:]):
            return None
        idx = len(errs_mm) - 1
        while idx > 0 and errs_mm[idx - 1] <= thresh_mm:
            idx -= 1
        return round(idx * dt, 2) if (len(errs_mm) - idx) >= hold_steps else None

    return {
        "init_err_mm": round(float(np.hypot(HOLE_XYZ[0] - init_xy[0], HOLE_XYZ[1] - init_xy[1]) * 1000.0), 2),
        "min_err_mm": round(min(errs_mm), 3),
        "final_err_mm": round(errs_mm[-1], 3),
        "peak_y_mm": round(max(abs(y) for y in signed_y_mm), 3),
        "max_abs_vy_m_s": round(max(abs(v) for v in vy_hist), 4),
        "y_reversals": y_reversals,
        "time_to_4mm_s": _sustained_time_s(4.0),
        "time_to_fine_s": _sustained_time_s(0.2925),
        "accel_sat_s": round(accel_sat_steps * dt, 2),
        "max_lag_rad": round(max_lag_rad, 6),
        "mean_v_track_err_m_s": round(float(np.mean(v_track_errs)), 4),
    }


def test_rank1_defaults_set_in_controller() -> None:
    ctrl = FrankaPegInHoleController()
    assert ctrl.kp_xy_vel_s1 == 7.5
    assert ctrl.kv_xy_damp == 0.35
    assert ctrl.nullspace_posture_gain_s1 == 1.5
    assert ctrl.xy_acceleration_limit_m_s2 == 3.5
    assert ctrl.q_ref_lag_limit_rad == 0.03


def test_nullspace_regularization_preserves_cartesian_motion() -> None:
    """Verify nullspace posture term pulls drifted joints toward home without altering J @ dq."""
    q_drifted = FRANKA_HOME_Q_RAD.copy()
    q_drifted[2] += 0.025
    q_drifted[4] -= 0.020
    _, jac = compute_franka_7dof_peg_tip_fk_and_jacobian(q_drifted)

    ctrl_no_null = FrankaPegInHoleController(nullspace_posture_gain_s1=0.0)
    ctrl_null = FrankaPegInHoleController(nullspace_posture_gain_s1=1.5)
    ctrl_no_null.reset(0)
    ctrl_null.reset(0)

    kwargs = dict(
        step_idx=1,
        num_steps=250,
        q_curr=q_drifted,
        peg_tip_pos_m=np.array([0.45, 0.01, 0.18], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    res_no_null = ctrl_no_null.compute_safe_action(**kwargs)
    res_null = ctrl_null.compute_safe_action(**kwargs)

    dx_no_null = jac @ (res_no_null.q_target - q_drifted)
    dx_null = jac @ (res_null.q_target - q_drifted)
    assert np.allclose(dx_no_null, dx_null, atol=1e-4)
    assert np.linalg.norm(res_null.q_target - FRANKA_HOME_Q_RAD) < np.linalg.norm(res_no_null.q_target - FRANKA_HOME_Q_RAD)


def test_post_clamp_q_ref_lag_never_exceeds_limit() -> None:
    ctrl = FrankaPegInHoleController(q_ref_lag_limit_rad=0.03)
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD.copy()
    for step_idx in range(40):
        # Inject artificial pre-clamp overshoot every 5 steps to verify telemetry reports post-clamp lag
        if step_idx > 0 and step_idx % 5 == 0 and ctrl._q_ref is not None:
            ctrl._q_ref = ctrl._q_ref + 0.015
        res = ctrl.compute_safe_action(
            step_idx=step_idx,
            num_steps=250,
            q_curr=q,
            peg_tip_pos_m=np.array([0.3406, 0.0, 0.2004], dtype=np.float32),
            peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.01,
            dt_s=0.01,
            contact_sensor_valid=True,
        )
        assert res.q_ref_lag_max_rad <= 0.03 + 1e-6
        q = (q + 0.3 * (res.q_target - q)).astype(np.float32)


def test_controlled_comparison_multi_config_and_perturbations() -> None:
    configs = [
        {"init_xy": (0.3406, 0.0)},
        {"init_xy": (0.38, 0.08)},
        {"init_xy": (0.42, -0.09)},
        {"init_xy": (0.485, 0.012)},
        {"init_xy": (0.3406, 0.0), "init_vel_xy": (0.0, 0.10)},
        {"init_xy": (0.38, 0.05), "noise_std_pos": 0.001, "noise_std_vel": 0.005},
        {"init_xy": (0.42, -0.04), "impulse_step": 80, "impulse_dv_xy": (0.0, 0.08)},
    ]
    for cfg in configs:
        res = run_offline_rollout(kp_xy_vel_s1=7.5, kv_xy_damp=0.35, **cfg)
        assert res["final_err_mm"] < 0.2925
        assert res["time_to_4mm_s"] is not None
        assert res["time_to_fine_s"] is not None
        assert res["max_lag_rad"] <= 0.03 + 1e-6


def test_fail_closed_and_safety_gates_preserved() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(0)
    q = FRANKA_HOME_Q_RAD.copy()

    # Non-finite velocity -> rejected FAIL_CLOSED
    res_nan_vel = ctrl.compute_safe_action(
        step_idx=1,
        num_steps=250,
        q_curr=q,
        peg_tip_pos_m=np.array([0.50, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([np.nan, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        contact_sensor_valid=True,
    )
    assert res_nan_vel.rejected is True
    assert res_nan_vel.controller_state == "FAIL_CLOSED"

    # Invalid Jacobian -> rejected FAIL_CLOSED or non-insertion
    res_bad_jac = ctrl.compute_safe_action(
        step_idx=1,
        num_steps=250,
        q_curr=q,
        peg_tip_pos_m=np.array([0.50, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        jacobian=np.full((3, 7), np.nan, dtype=np.float32),
        contact_sensor_valid=True,
    )
    assert res_bad_jac.rejected is True
    assert res_bad_jac.insertion_allowed is False

    # SAFE_HOVER vs FINE_ALIGNMENT vs INSERTION boundaries
    res_hover = ctrl.compute_safe_action(
        step_idx=1,
        num_steps=250,
        q_curr=q,
        peg_tip_pos_m=np.array([0.503, 0.0, 0.20], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        contact_sensor_valid=True,
    )
    assert res_hover.controller_state == "SAFE_HOVER"
    assert res_hover.insertion_allowed is False

    res_fine_invalid_sensor = ctrl.compute_safe_action(
        step_idx=2,
        num_steps=250,
        q_curr=q,
        peg_tip_pos_m=np.array([0.5001, 0.0, 0.043], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=None,
        action_scale=0.01,
        contact_sensor_valid=True,
    )
    assert res_fine_invalid_sensor.controller_state == "FINE_ALIGNMENT"
    assert res_fine_invalid_sensor.insertion_allowed is False

    # Frozen Jacobian function still returns (3,) and (3, 7) finite outputs
    tip, jac = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
    assert tip.shape == (3,) and jac.shape == (3, 7)
    assert bool(np.isfinite(tip).all() and np.isfinite(jac).all())
