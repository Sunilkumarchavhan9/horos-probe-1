import json
from pathlib import Path
import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FrankaPegInHoleController,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)

HOLE_XYZ = (0.500, 0.000, 0.035)


def test_zero_decay_in_far_field_even_with_misaligned_velocity() -> None:
    ctrl = FrankaPegInHoleController(q_ref_braking_decay=0.80, velocity_ema_alpha=1.0)
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD.copy()
    ctrl._q_ref = q + 0.025
    # Exact Smoke-24 s=100 condition: err = 80.02 mm > 35 mm, dot < 0
    res = ctrl.compute_safe_action(
        step_idx=100,
        num_steps=400,
        q_curr=q,
        peg_tip_pos_m=np.array([0.425, -0.027, 0.18], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.0033, -0.0453, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert res.q_ref_decay_active is False
    assert res.q_ref_decay_factor_applied == 1.0
    assert res.q_ref_decay_reason == "outside_braking_zone"
    assert res.q_ref_lag_max_rad >= 0.024


def test_decay_activates_during_near_target_braking() -> None:
    ctrl = FrankaPegInHoleController(q_ref_braking_decay=0.80, velocity_ema_alpha=1.0)
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD.copy()
    ctrl._q_ref = q + 0.025
    # Near target (err = 2 mm <= 35 mm) with fast outgoing velocity -> vc_n < 0.8 * vs_n
    res = ctrl.compute_safe_action(
        step_idx=10,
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
    assert res.q_ref_decay_active is True
    assert np.isclose(res.q_ref_decay_factor_applied, 0.80)
    assert res.q_ref_decay_reason in ("near_target_braking_dot", "near_target_braking_mag")
    assert res.q_ref_lag_max_rad <= 0.020 + 1e-5


def test_near_target_dot_only_activates_decay_and_neither_does_not() -> None:
    ctrl = FrankaPegInHoleController(q_ref_braking_decay=0.80, velocity_ema_alpha=1.0)
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD.copy()
    ctrl._q_ref = q + 0.025
    # Inside 35 mm (err = 25 mm): peg moving fast +Y while hole is -Y so v_cmd reverses (-Y) with |v_cmd| >= 0.8*|vel_xy|
    # Use _prev_v_cmd_xy opposite to vel_xy so dot_cond=True and mag_cond=False
    ctrl._prev_v_cmd_xy = np.array([0.0, -0.09], dtype=np.float32)
    r_dot = ctrl.compute_safe_action(
        step_idx=10,
        num_steps=400,
        q_curr=q,
        peg_tip_pos_m=np.array([0.500, 0.025, 0.18], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.0, 0.10, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert r_dot.q_ref_decay_active is True
    assert r_dot.q_ref_decay_reason == "near_target_braking_dot"

    # Inside 35 mm (err = 30 mm): accelerating cleanly in same direction as target -> neither condition holds
    ctrl.reset(3402026)
    ctrl._q_ref = q + 0.025
    r_none = ctrl.compute_safe_action(
        step_idx=10,
        num_steps=400,
        q_curr=q,
        peg_tip_pos_m=np.array([0.470, 0.0, 0.18], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.02, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.01,
        dt_s=0.01,
        contact_sensor_valid=True,
    )
    assert r_none.q_ref_decay_active is False
    assert r_none.q_ref_decay_reason == "not_braking"


def test_smoke25_decay_converges_on_lateral_pd_lag_plant() -> None:
    ctrl = FrankaPegInHoleController(q_ref_braking_decay=0.80)
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD.copy().astype(np.float64)
    q[0] += 0.09
    dq = np.zeros(7, dtype=np.float64)
    dt = 0.01
    sdt = dt / 4.0
    ey_hist: list[float] = []
    err_hist: list[float] = []
    far_field_decays = 0

    for k in range(400):
        tip, jac = compute_franka_7dof_peg_tip_fk_and_jacobian(q.astype(np.float32))
        v_tip = jac.astype(np.float64) @ dq
        res = ctrl.compute_safe_action(
            step_idx=k,
            num_steps=400,
            q_curr=q.astype(np.float32),
            peg_tip_pos_m=tip.astype(np.float32),
            peg_tip_velocity_m_s=v_tip.astype(np.float32),
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.01,
            dt_s=dt,
            contact_sensor_valid=True,
        )
        if res.q_ref_decay_active and (res.radial_alignment_error_m or 0.0) > 0.035 + 1e-6:
            far_field_decays += 1
        qt = res.q_target.astype(np.float64)
        for _ in range(4):
            dq = dq + (18.0 * (qt - q) - 2.6 * dq) * sdt
            q = np.clip(q + dq * sdt, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)
        tn, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q.astype(np.float32))
        ey_hist.append(float(-tn[1]) * 1000.0)
        err_hist.append(float(np.hypot(0.5 - tn[0], -tn[1])) * 1000.0)

    assert far_field_decays == 0
    assert min(err_hist) < 0.2925
    assert err_hist[-1] < 4.0


def test_smoke24_telemetry_replay_zero_far_field_decay() -> None:
    tel_path = Path(
        "Research-003/experiments/phase043_modal_smoke_24_artifacts/phase043-modal-smoke-24/episodes/ep_pilot_0000_telemetry.json"
    )
    if not tel_path.exists():
        return
    frames = json.loads(tel_path.read_text(encoding="utf-8"))["frames"]
    ctrl = FrankaPegInHoleController(q_ref_braking_decay=0.80)
    ctrl.reset(3402026)
    far_field_decays = 0
    for fr in frames:
        qc = np.array(fr["q_current"], dtype=np.float32)
        ex, ey = fr["xy_position_error_m"]
        tip = np.array([0.5 - ex, 0.0 - ey, 0.18], dtype=np.float32)
        vt = np.array(fr["peg_tip_velocity_m_s"], dtype=np.float32)
        res = ctrl.compute_safe_action(
            step_idx=int(fr["step_idx"]),
            num_steps=400,
            q_curr=qc,
            peg_tip_pos_m=tip,
            peg_tip_velocity_m_s=vt,
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.01,
            dt_s=0.01,
            contact_sensor_valid=True,
        )
        if res.q_ref_decay_active and (res.radial_alignment_error_m or 0.0) > 0.035 + 1e-6:
            far_field_decays += 1
    assert far_field_decays == 0
