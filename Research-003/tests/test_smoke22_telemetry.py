import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FrankaPegInHoleController,
)

HOLE_XYZ = (0.500, 0.000, 0.035)


def test_smoke22_per_frame_telemetry_fields_complete_and_finite_400_steps() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(3402026)
    assert ctrl._last_v_des_xy is None
    assert ctrl._last_v_base_xy is None

    q = FRANKA_HOME_Q_RAD.copy()
    pos = np.array([0.3406, 0.0, 0.2004], dtype=np.float64)
    vel = np.zeros(3, dtype=np.float64)
    dt = 0.01
    tau_v = 0.06

    frames = []
    for k in range(400):
        res = ctrl.compute_safe_action(
            step_idx=k,
            num_steps=400,
            q_curr=q,
            peg_tip_pos_m=pos.astype(np.float32),
            peg_tip_velocity_m_s=vel.astype(np.float32),
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.01,
            dt_s=dt,
            contact_sensor_valid=True,
        )
        assert res.q_current is not None and len(res.q_current) == 7
        assert res.q_target_minus_q_current is not None and len(res.q_target_minus_q_current) == 7
        assert np.allclose(
            np.array(res.q_target_minus_q_current),
            res.q_target - np.array(res.q_current),
            atol=1e-5,
        )
        assert res.peg_tip_velocity_m_s is not None and bool(np.isfinite(res.peg_tip_velocity_m_s).all())
        assert res.filtered_peg_tip_velocity_xy_m_s is not None and bool(
            np.isfinite(res.filtered_peg_tip_velocity_xy_m_s).all()
        )
        assert res.xy_position_error_m is not None and bool(np.isfinite(res.xy_position_error_m).all())
        assert bool(np.isfinite(res.xy_velocity_command_m_s).all())
        assert bool(np.isfinite(res.xy_acceleration_command_m_s2).all())
        assert isinstance(res.joint_acc_clipped, bool)
        assert res.joint_acc_clipped == ("joint_acceleration_limit" in res.clip_reasons)
        assert isinstance(res.descent_gate_reason, str) and len(res.descent_gate_reason) > 0
        assert np.isfinite(res.dz_hover_m)
        if res.controller_state in ("XY_APPROACH", "SAFE_HOVER", "FINE_ALIGNMENT"):
            assert res.desired_xy_velocity_m_s is not None and bool(np.isfinite(res.desired_xy_velocity_m_s).all())
            assert res.prev_commanded_xy_velocity_m_s is not None and bool(
                np.isfinite(res.prev_commanded_xy_velocity_m_s).all()
            )
        frames.append(res)
        vc = np.array([res.xy_velocity_command_m_s[0], res.xy_velocity_command_m_s[1], 0.0], dtype=np.float64)
        vel = vel + (dt / tau_v) * (vc - vel)
        pos = pos + vel * dt
        q = res.q_target

    assert len(frames) == 400
    assert frames[-1].controller_state == "TERMINAL"
    assert frames[-1].desired_xy_velocity_m_s is None
    assert frames[-1].prev_commanded_xy_velocity_m_s is None
    assert frames[-1].dz_hover_m == 0.0

    ctrl.reset(3402026)
    assert ctrl._last_v_des_xy is None
    assert ctrl._last_v_base_xy is None
    assert ctrl._prev_v_cmd_xy is None


def test_smoke22_frozen_controller_invariants_unchanged() -> None:
    ctrl = FrankaPegInHoleController()
    assert ctrl.kp_xy_vel_s1 == 7.5
    assert ctrl.kv_xy_damp == 0.35
    assert ctrl.nullspace_posture_gain_s1 == 1.5
    assert ctrl.enable_sign_aware_braking is True
    assert ctrl.hover_max_lateral_speed_m_s == 0.03
    assert ctrl.xy_acceleration_limit_m_s2 == 3.5
    assert ctrl.xy_speed_limit_m_s == 0.22
    assert ctrl.q_ref_lag_limit_rad == 0.03
