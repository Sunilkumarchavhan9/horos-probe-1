"""Regression tests for Smoke-12 damped XY convergence, rigid-body peg-tip velocity,
and synthetic second-order plant evaluation (not an Isaac Sim physics validation).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.franka_peginhole_controller import (  # noqa: E402
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FrankaPegInHoleController,
)
from probe1_3d.isaac_live_scene import compute_peg_tip_velocity_w  # noqa: E402

HOLE_XYZ = (0.50, 0.0, 0.035)


def test_rigid_body_peg_tip_velocity_kinematics() -> None:
    # Downward peg: r_tip_world = [0, 0, -0.030], omega = [0, 10, 0] -> cross(omega, r) = [-0.30, 0, 0]
    down_quat = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    v_tip = compute_peg_tip_velocity_w(
        np.array([0.10, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 10.0, 0.0], dtype=np.float32),
        down_quat,
        peg_length_m=0.060,
    )
    assert np.allclose(v_tip, np.array([-0.20, 0.0, 0.0], dtype=np.float32), atol=1e-5)


def test_01_large_xy_error_commands_motion_toward_target() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(1)
    res = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.3403, -0.0002, 0.2004], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert not res.rejected
    assert res.controller_state == "XY_APPROACH"
    assert res.xy_damping_active is True
    assert res.xy_velocity_command_m_s[0] > 0.0
    assert res.commanded_cartesian_delta_m[2] == 0.0


def test_02_positive_velocity_toward_target_reduces_acceleration() -> None:
    ctrl = FrankaPegInHoleController(velocity_ema_alpha=1.0)
    ctrl.reset(2)
    res_zero = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.496, 0.0, 0.200], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    ctrl.reset(2)
    res_moving = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.496, 0.0, 0.200], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.02, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert res_moving.xy_acceleration_command_m_s2[0] < res_zero.xy_acceleration_command_m_s2[0]
    assert res_moving.xy_velocity_command_m_s[0] < res_zero.xy_velocity_command_m_s[0]


def test_03_excessive_velocity_toward_target_triggers_deceleration() -> None:
    ctrl = FrankaPegInHoleController(velocity_ema_alpha=1.0)
    ctrl.reset(3)
    res = ctrl.compute_safe_action(
        step_idx=10,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.490, 0.0, 0.200], dtype=np.float32),  # 10 mm away
        peg_tip_velocity_m_s=np.array([0.30, 0.0, 0.0], dtype=np.float32),  # excessive 0.30 m/s
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert res.xy_acceleration_command_m_s2[0] < 0.0
    assert res.xy_velocity_command_m_s[0] < 0.30


def test_04_velocity_away_from_target_commands_corrective_acceleration() -> None:
    ctrl = FrankaPegInHoleController(velocity_ema_alpha=1.0)
    ctrl.reset(4)
    res = ctrl.compute_safe_action(
        step_idx=10,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.450, 0.0, 0.200], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([-0.10, 0.0, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    assert res.xy_acceleration_command_m_s2[0] > 0.0


def test_05_near_target_motion_settles_without_oscillation() -> None:
    ctrl = FrankaPegInHoleController(velocity_ema_alpha=1.0)
    ctrl.reset(5)
    pos = np.array([0.498, 0.001, 0.043], dtype=np.float32)
    vel = np.array([0.01, -0.005, 0.0], dtype=np.float32)
    q = FRANKA_HOME_Q_RAD.copy()
    for step_idx in range(40):
        res = ctrl.compute_safe_action(
            step_idx=step_idx,
            num_steps=250,
            q_curr=q,
            peg_tip_pos_m=pos,
            peg_tip_velocity_m_s=vel,
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.015,
            dt_s=0.01,
        )
        # First-order actuator lag synthetic update
        v_target = np.array([res.xy_velocity_command_m_s[0], res.xy_velocity_command_m_s[1], 0.0], dtype=np.float32)
        vel = vel + (v_target - vel) * 0.4
        pos = pos + vel * 0.01
        q = res.q_target
    final_err = float(np.hypot(pos[0] - 0.50, pos[1]))
    assert final_err < 0.0002925


def test_06_diagonal_xy_commands_respect_vector_norm_speed_limit() -> None:
    ctrl = FrankaPegInHoleController(xy_speed_limit_m_s=0.20, velocity_ema_alpha=1.0)
    ctrl.reset(6)
    res = ctrl.compute_safe_action(
        step_idx=0,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.30, 0.20, 0.20], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.25, -0.25, 0.0], dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.zeros(3, dtype=np.float32),
        action_scale=0.015,
    )
    speed = float(np.hypot(res.xy_velocity_command_m_s[0], res.xy_velocity_command_m_s[1]))
    assert speed <= 0.20 + 1e-5


def test_07_and_08_missing_nan_or_malformed_velocity_fails_safely() -> None:
    ctrl = FrankaPegInHoleController()
    ctrl.reset(7)

    for bad_vel in (
        None,
        np.array([np.nan, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0], dtype=np.float32),
    ):
        res = ctrl.compute_safe_action(
            step_idx=10,
            num_steps=250,
            q_curr=FRANKA_HOME_Q_RAD,
            peg_tip_pos_m=np.array([0.50, 0.0, 0.043], dtype=np.float32),
            peg_tip_velocity_m_s=bad_vel,
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.015,
            contact_sensor_valid=True,
        )
        assert res.rejected is True
        assert res.controller_state == "FAIL_CLOSED"
        assert res.insertion_allowed is False
        assert res.descent_gate_active is True


def test_09_and_10_frozen_safety_gates_and_recovery_preserved() -> None:
    ctrl = FrankaPegInHoleController()
    assert ctrl.coarse_alignment_threshold_m == 0.004
    assert abs(ctrl.fine_alignment_threshold_m - 0.0002925) < 1e-9
    assert abs(ctrl.available_radial_clearance_m - 0.00045) < 1e-9
    assert ctrl.hover_clearance_m == 0.008

    ctrl.reset(10)
    res_rec = ctrl.compute_safe_action(
        step_idx=50,
        num_steps=250,
        q_curr=FRANKA_HOME_Q_RAD,
        peg_tip_pos_m=np.array([0.50, 0.0, 0.030], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
        hole_center_xyz=HOLE_XYZ,
        contact_force_n=np.array([0.0, 0.0, 30.0], dtype=np.float32),
        action_scale=0.015,
    )
    assert res_rec.controller_state == "RECOVERY"
    assert res_rec.insertion_allowed is False
    assert res_rec.commanded_cartesian_delta_m[2] > 0.0


def test_11_tighter_reference_lag_respects_joint_limits() -> None:
    ctrl = FrankaPegInHoleController(q_ref_lag_limit_rad=0.03)
    ctrl.reset(11)
    q = FRANKA_HOME_Q_RAD.copy()
    for step_idx in range(20):
        res = ctrl.compute_safe_action(
            step_idx=step_idx,
            num_steps=250,
            q_curr=q,
            peg_tip_pos_m=np.array([0.34, 0.0, 0.20], dtype=np.float32),
            peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.015,
        )
        assert res.q_ref_lag_max_rad <= 0.03 + 1e-5
        assert bool(np.all(res.q_target >= FRANKA_JOINT_LOWER_RAD))
        assert bool(np.all(res.q_target <= FRANKA_JOINT_UPPER_RAD))
        # Simulate slow physical tracking (50% of commanded step)
        q = (q + 0.5 * (res.q_target - q)).astype(np.float32)


def test_12_deterministic_repeatability() -> None:
    outputs = []
    for _ in range(2):
        ctrl = FrankaPegInHoleController()
        ctrl.reset(3402026)
        res = ctrl.compute_safe_action(
            step_idx=5,
            num_steps=250,
            q_curr=FRANKA_HOME_Q_RAD,
            peg_tip_pos_m=np.array([0.45, -0.02, 0.15], dtype=np.float32),
            peg_tip_velocity_m_s=np.array([0.05, 0.02, 0.0], dtype=np.float32),
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.015,
        )
        outputs.append((res.q_target, res.xy_velocity_command_m_s, res.controller_state))
    assert np.allclose(outputs[0][0], outputs[1][0])
    assert outputs[0][1] == outputs[1][1]
    assert outputs[0][2] == outputs[1][2]


def run_synthetic_second_order_plant_rollout(
    *,
    init_tip_xyz: Tuple[float, float, float] = (0.3403, -0.0002, 0.2004),
    init_vel_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    dt_s: float = 0.01,
    num_steps: int = 250,
    noise_std_m_s: float = 0.0,
) -> Dict[str, float]:
    """Synthetic second-order inertial plant (tau_v * dv/dt + v = v_cmd) for offline
    control-system comparison only — NOT an Isaac Sim physics validation."""
    rng = np.random.default_rng(3402026)
    ctrl = FrankaPegInHoleController()
    ctrl.reset(3402026)
    q = FRANKA_HOME_Q_RAD.copy()
    pos = np.array(init_tip_xyz, dtype=np.float64)
    vel = np.array(init_vel_xyz, dtype=np.float64)
    tau_v = 0.06  # 60 ms inertial actuator lag

    errs = []
    peak_v_cmd = 0.0
    peak_a_cmd = 0.0
    max_lag = 0.0
    settling_step = float(num_steps)
    for step_idx in range(num_steps):
        v_meas = vel + (rng.normal(0.0, noise_std_m_s, size=3) if noise_std_m_s > 0.0 else 0.0)
        res = ctrl.compute_safe_action(
            step_idx=step_idx,
            num_steps=num_steps,
            q_curr=q,
            peg_tip_pos_m=pos.astype(np.float32),
            peg_tip_velocity_m_s=v_meas.astype(np.float32),
            hole_center_xyz=HOLE_XYZ,
            contact_force_n=np.zeros(3, dtype=np.float32),
            action_scale=0.015,
            dt_s=dt_s,
        )
        v_cmd_3d = np.array(
            [
                res.xy_velocity_command_m_s[0],
                res.xy_velocity_command_m_s[1],
                res.commanded_cartesian_delta_m[2] / dt_s,
            ],
            dtype=np.float64,
        )
        acc = (v_cmd_3d - vel) / tau_v
        vel = vel + acc * dt_s
        pos = pos + vel * dt_s
        q = res.q_target.copy()

        err = float(np.hypot(pos[0] - HOLE_XYZ[0], pos[1] - HOLE_XYZ[1]))
        errs.append(err)
        peak_v_cmd = max(peak_v_cmd, float(np.hypot(res.xy_velocity_command_m_s[0], res.xy_velocity_command_m_s[1])))
        peak_a_cmd = max(peak_a_cmd, float(np.hypot(res.xy_acceleration_command_m_s2[0], res.xy_acceleration_command_m_s2[1])))
        max_lag = max(max_lag, float(res.q_ref_lag_max_rad))
        if err <= 0.004 and settling_step == float(num_steps):
            settling_step = float(step_idx)

    return {
        "final_xy_err_mm": round(errs[-1] * 1000.0, 4),
        "max_xy_err_mm": round(max(errs) * 1000.0, 4),
        "settling_time_s": round(settling_step * dt_s, 3),
        "peak_v_cmd_m_s": round(peak_v_cmd, 4),
        "peak_a_cmd_m_s2": round(peak_a_cmd, 4),
        "max_q_ref_lag_rad": round(max_lag, 6),
    }


def test_synthetic_second_order_plant_converges_without_overshoot() -> None:
    metrics = run_synthetic_second_order_plant_rollout()
    assert metrics["final_xy_err_mm"] < 0.2925
    assert metrics["max_xy_err_mm"] <= 160.0
    assert metrics["settling_time_s"] < 2.0
    assert metrics["max_q_ref_lag_rad"] <= 0.03 + 1e-5
