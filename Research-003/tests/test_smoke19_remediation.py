import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FrankaPegInHoleController,
)

HOLE_XYZ = (0.500, 0.000, 0.035)


def test_braking_positive_vel_negative_error_strictly_decelerates() -> None:
    ctrl = FrankaPegInHoleController(enable_sign_aware_braking=True)
    ctrl.reset(0)
    ctrl._prev_v_cmd_xy = np.array([0.0, 0.0956], dtype=np.float32)
    pos_err = np.array([0.0, -0.00685], dtype=np.float32)
    v_hist = []
    for _ in range(5):
        # Simulate measured vel spiking even higher (like Smoke-17 f=34..39)
        _, v_cmd, a_cmd = ctrl._compute_damped_xy_command(
            pos_err, np.array([0.0, 0.21], dtype=np.float32), dt_s=0.01, scale_ratio=0.01 / 0.015
        )
        assert float(np.linalg.norm(a_cmd)) <= 3.5 + 1e-4
        v_hist.append(float(v_cmd[1]))
    assert v_hist[0] < 0.0956
    assert all(v_hist[i + 1] <= v_hist[i] for i in range(len(v_hist) - 1))
    assert v_hist[-1] < 0.0  # transitioned smoothly into braking toward target


def test_braking_negative_vel_positive_error_strictly_decelerates() -> None:
    ctrl = FrankaPegInHoleController(enable_sign_aware_braking=True)
    ctrl.reset(0)
    ctrl._prev_v_cmd_xy = np.array([0.0, -0.0956], dtype=np.float32)
    pos_err = np.array([0.0, 0.00685], dtype=np.float32)
    v_hist = []
    for _ in range(5):
        _, v_cmd, a_cmd = ctrl._compute_damped_xy_command(
            pos_err, np.array([0.0, -0.21], dtype=np.float32), dt_s=0.01, scale_ratio=0.01 / 0.015
        )
        assert float(np.linalg.norm(a_cmd)) <= 3.5 + 1e-4
        v_hist.append(float(v_cmd[1]))
    assert v_hist[0] > -0.0956
    assert all(v_hist[i + 1] >= v_hist[i] for i in range(len(v_hist) - 1))
    assert v_hist[-1] > 0.0


def test_braking_approaching_zero_no_overshoot_or_sign_chatter() -> None:
    ctrl = FrankaPegInHoleController(enable_sign_aware_braking=True)
    ctrl.reset(0)
    ctrl._prev_v_cmd_xy = np.array([0.015, 0.0], dtype=np.float32)
    signs = []
    for _ in range(15):
        _, v_cmd, a_cmd = ctrl._compute_damped_xy_command(
            np.array([1e-5, 0.0], dtype=np.float32),
            np.array([0.005, 0.0], dtype=np.float32),
            dt_s=0.01,
            scale_ratio=0.01 / 0.015,
        )
        assert float(np.linalg.norm(a_cmd)) <= 3.5 + 1e-4
        assert float(v_cmd[0]) >= 0.0
        if abs(float(v_cmd[0])) > 1e-4:
            signs.append(1 if v_cmd[0] > 0 else -1)
    assert len(set(signs)) <= 1


def test_safe_hover_lateral_speed_gate_and_hysteresis() -> None:
    ctrl = FrankaPegInHoleController(hover_max_lateral_speed_m_s=0.03, velocity_ema_alpha=1.0)
    ctrl.reset(0)
    q = FRANKA_HOME_Q_RAD.copy()

    # High lateral speed (0.10 m/s > 0.03 m/s) -> holds altitude (dz = 0.0)
    res_fast = ctrl.compute_safe_action(
        step_idx=10,
        num_steps=250,
        q_curr=q,
        peg_tip_pos_m=np.array([0.498, 0.0, 0.188], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.10, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert res_fast.controller_state == "SAFE_HOVER"
    assert res_fast.descent_gate_reason == "holding_altitude_for_lateral_speed_gate"
    assert res_fast.commanded_cartesian_delta_m[2] == 0.0

    # Low lateral speed (0.02 m/s <= 0.03 m/s) -> descends to safe hover plane
    res_slow = ctrl.compute_safe_action(
        step_idx=11,
        num_steps=250,
        q_curr=q,
        peg_tip_pos_m=np.array([0.498, 0.0, 0.188], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.02, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert res_slow.controller_state == "SAFE_HOVER"
    assert res_slow.descent_gate_reason == "descending_to_safe_hover_plane_only"
    assert res_slow.commanded_cartesian_delta_m[2] < 0.0

    # Hysteresis: 0.033 m/s is within 0.03 + 0.005 -> keeps descending without chatter
    res_hyst = ctrl.compute_safe_action(
        step_idx=12,
        num_steps=250,
        q_curr=q,
        peg_tip_pos_m=np.array([0.498, 0.0, 0.188], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.033, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert res_hyst.controller_state == "SAFE_HOVER"
    assert res_hyst.commanded_cartesian_delta_m[2] < 0.0

    # Above 0.035 m/s -> pauses vertical descent again
    res_pause = ctrl.compute_safe_action(
        step_idx=13,
        num_steps=250,
        q_curr=q,
        peg_tip_pos_m=np.array([0.498, 0.0, 0.188], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.040, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert res_pause.commanded_cartesian_delta_m[2] == 0.0


def test_combined_remediation_converges_on_2nd_order_plant() -> None:
    ctrl = FrankaPegInHoleController(enable_sign_aware_braking=True, hover_max_lateral_speed_m_s=0.03)
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD.copy()
    pos = np.array([0.3406, 0.0, 0.2004], dtype=np.float64)
    vel = np.array([0.0, 0.10, 0.0], dtype=np.float64)
    dt = 0.01
    tau_v = 0.06
    for k in range(250):
        res = ctrl.compute_safe_action(
            step_idx=k,
            num_steps=250,
            q_curr=q,
            peg_tip_pos_m=pos.astype(np.float32),
            peg_tip_velocity_m_s=vel.astype(np.float32),
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.01,
            dt_s=dt,
            contact_sensor_valid=True,
        )
        vc = np.array([res.xy_velocity_command_m_s[0], res.xy_velocity_command_m_s[1], 0.0], dtype=np.float64)
        vel = vel + (dt / tau_v) * (vc - vel)
        pos = pos + vel * dt
        q = res.q_target
    final_err_mm = float(np.hypot(pos[0] - 0.5, pos[1]) * 1000.0)
    assert final_err_mm < 0.2925
