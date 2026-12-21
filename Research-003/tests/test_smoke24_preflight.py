import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FrankaPegInHoleController,
)

HOLE_XYZ = (0.500, 0.000, 0.035)


def test_smoke24_qref_decay_telemetry_and_schedule() -> None:
    ctrl = FrankaPegInHoleController(q_ref_braking_decay=0.80, velocity_ema_alpha=1.0)
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD.copy()

    # Step 0: init
    r0 = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=400,
        q_curr=q,
        peg_tip_pos_m=np.array([0.502, 0.0, 0.18], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.10, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert r0.q_ref_decay_active is False
    assert r0.q_ref_decay_factor_applied == 1.0
    assert r0.q_ref_decay_reason == "first_step_init"

    # Inject 0.025 rad lag while peg tip is moving away from hole -> braking active
    ctrl._q_ref = q + 0.025
    r1 = ctrl.compute_safe_action(
        step_idx=1,
        num_steps=400,
        q_curr=q,
        peg_tip_pos_m=np.array([0.502, 0.0, 0.18], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.10, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert r1.q_ref_decay_active is True
    assert np.isclose(r1.q_ref_decay_factor_applied, 0.80)
    assert r1.q_ref_decay_reason in ("near_target_braking_dot", "near_target_braking_mag")
    assert r1.q_ref_before_decay is not None and len(r1.q_ref_before_decay) == 7
    assert r1.q_ref_after_decay is not None and len(r1.q_ref_after_decay) == 7
    before_lag = np.array(r1.q_ref_before_decay) - q
    after_lag = np.array(r1.q_ref_after_decay) - q
    assert np.allclose(after_lag, before_lag * 0.80, atol=1e-5)

    # Terminal step disables decay cleanly
    rt = ctrl.compute_safe_action(
        step_idx=399,
        num_steps=400,
        q_curr=q,
        peg_tip_pos_m=np.array([0.502, 0.0, 0.18], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.10, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert rt.controller_state == "TERMINAL"
    assert rt.q_ref_decay_active is False
    assert rt.q_ref_decay_reason == "xy_damping_inactive"
    assert rt.q_ref_decay_factor_applied == 1.0


def test_smoke24_no_stale_decay_state_across_reset() -> None:
    ctrl = FrankaPegInHoleController(q_ref_braking_decay=0.80)
    ctrl.reset(1)
    q = FRANKA_HOME_Q_RAD.copy()
    ctrl._q_ref = q + 0.025
    ctrl.compute_safe_action(
        step_idx=1,
        num_steps=400,
        q_curr=q,
        peg_tip_pos_m=np.array([0.502, 0.0, 0.18], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.10, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    ctrl.reset(2)
    assert ctrl._q_ref is None
    assert ctrl._prev_v_cmd_xy is None
    assert ctrl._hover_descending is False
    assert ctrl.last_step_result is None
