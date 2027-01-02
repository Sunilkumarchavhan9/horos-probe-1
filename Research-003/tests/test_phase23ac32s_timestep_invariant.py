"""AC.32S offline validation tests (updated in AC.33R1 to pass explicit test-only fixtures)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from probe1_3d.franka_contact_touch_diagnostic_ac32s import (
    AC32S_PARAMETER_APPROVAL_STATUS,
    STAGE_ABORT,
    STAGE_COMPLETE,
    STAGE_CONTACT_DETECTION,
    STAGE_CONTACT_HOLD,
    STAGE_CONTROLLED_DESCENT,
    STAGE_SAFE_RETRACTION,
    FrankaContactTouchDiagnosticAC32S,
)
from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_world_model.phase21_episode_collector import (
    ALLOWED_CONTROLLER_VERSIONS,
    CONTROLLER_VERSION_V1,
    CONTROLLER_VERSION_V2,
    CONTROLLER_VERSION_V2_1,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
AC32_CFG = REPO_ROOT / "Research-003" / "configs" / "phase23ac32_contact_touch_01.json"
AC32R_CFG = REPO_ROOT / "Research-003" / "configs" / "phase23ac32r_contact_touch_candidate_01.json"
AC32S_CFG = REPO_ROOT / "Research-003" / "configs" / "phase23ac32s_contact_touch_candidate_01.json"

DOWN_QUAT_WXYZ = (0.0, 1.0, 0.0, 0.0)


def _test_only_ctrl(**overrides: object) -> FrankaContactTouchDiagnosticAC32S:
    """Explicit test-only fixture factory (never loaded by production/live paths)."""
    base: dict[str, object] = {
        "contact_force_threshold_n": 0.5,
        "abort_force_threshold_n": 25.0,
        "descent_velocity_m_s": 0.01,
        "max_descent_velocity_m_s": 0.02,
        "descent_acceleration_limit_m_s2": 0.10,
        "descent_step_limit_m": 0.005,
        "retract_velocity_m_s": 0.02,
        "retract_clearance_m": 0.008,
        "max_dt_jump_ratio": 2.0,
        "max_descent_duration_s": 2.0,
        "max_descent_steps": 2000,
        "contact_hold_duration_s": 0.05,
        "max_below_rim_m": 0.0,
        "descent_requires_fine_alignment": False,
        "expected_substeps_per_control": 5,
    }
    base.update(overrides)
    return FrankaContactTouchDiagnosticAC32S(**base)  # type: ignore[arg-type]


def _hole() -> tuple[float, float, float]:
    return (0.45, 0.0, 0.035)


def _zero_f() -> np.ndarray:
    return np.zeros((3,), dtype=np.float32)


def _subs(val: float = 0.0, n: int = 5) -> list[float]:
    return [val] * n


def _integrate_descent(hz: int, duration_s: float = 0.20) -> tuple[float, float, float]:
    dt = 1.0 / hz
    steps = int(round(duration_s * hz))
    ctrl = _test_only_ctrl()
    hx, hy, hz_rim = _hole()
    pos = np.array([hx, hy, hz_rim + 0.008], dtype=np.float32)
    vel = np.zeros((3,), dtype=np.float32)
    q = FRANKA_HOME_Q_RAD.copy()
    ts = 10_000_000

    r = ctrl.step(
        step_idx=0, q_curr=q, hole_center_xyz=_hole(), contact_force_n=_zero_f(),
        control_dt_s=dt, timestamp_ns=ts, peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel,
        substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    total_dz = 0.0
    final_v = 0.0
    for i in range(steps):
        ts += int(round(dt * 1e9))
        r = ctrl.step(
            step_idx=i + 1, q_curr=r.q_target, hole_center_xyz=_hole(), contact_force_n=_zero_f(),
            control_dt_s=dt, timestamp_ns=ts, peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel,
            substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
        )
        assert not r.rejected
        total_dz += r.commanded_cartesian_delta_m[2]
        pos[2] += r.commanded_cartesian_delta_m[2]
        final_v = r.commanded_descent_velocity_m_s
    return total_dz, final_v, r.descent_elapsed_s


@pytest.mark.parametrize("hz", [50, 100, 200, 500])
def test_timestep_invariance_across_supported_frequencies(hz: int) -> None:
    total_dz, final_v, elapsed_s = _integrate_descent(hz, duration_s=0.20)
    assert abs(final_v - (-0.01)) <= 1e-5
    assert abs(elapsed_s - 0.20) <= 1e-4
    dt = 1.0 / hz
    euler_expected = -(0.0015 + 0.5 * 0.01 * dt)
    assert abs(total_dz - euler_expected) <= 5e-5


def test_cross_frequency_consistency_50_vs_500_hz() -> None:
    dz_50, v_50, _ = _integrate_descent(50, duration_s=0.20)
    dz_100, v_100, _ = _integrate_descent(100, duration_s=0.20)
    dz_200, v_200, _ = _integrate_descent(200, duration_s=0.20)
    dz_500, v_500, _ = _integrate_descent(500, duration_s=0.20)
    assert v_50 == v_100 == v_200 == v_500 == pytest.approx(-0.01, abs=1e-5)
    assert abs(dz_500 - (-0.0015)) < abs(dz_50 - (-0.0015))
    assert abs(dz_200 - (-0.0015)) < abs(dz_100 - (-0.0015))


def test_invalid_missing_mismatched_and_jumping_timesteps_fail_closed() -> None:
    hx, hy, hz = _hole()
    pos = np.array([hx, hy, hz + 0.02], dtype=np.float32)
    vel = np.zeros((3,), dtype=np.float32)

    for bad_dt in [None, 0.0, -0.01, math.nan, math.inf, True]:
        c = _test_only_ctrl()
        res = c.step(
            step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole(),
            contact_force_n=_zero_f(), control_dt_s=bad_dt, peg_tip_pos_m=pos,
            peg_tip_velocity_m_s=vel, substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
        )
        assert res.stage == STAGE_ABORT and res.rejected is True

    c_mis = _test_only_ctrl(expected_control_dt_s=0.01)
    r_mis = c_mis.step(
        step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole(),
        contact_force_n=_zero_f(), control_dt_s=0.02, peg_tip_pos_m=pos,
        peg_tip_velocity_m_s=vel, substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    assert r_mis.stage == STAGE_ABORT and "control_dt_mismatch" in (r_mis.abort_reason or "")

    c_jmp = _test_only_ctrl(max_dt_jump_ratio=2.0)
    r0 = c_jmp.step(
        step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole(),
        contact_force_n=_zero_f(), control_dt_s=0.002, timestamp_ns=2_000_000,
        peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel, substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    assert not r0.rejected
    r1 = c_jmp.step(
        step_idx=1, q_curr=r0.q_target, hole_center_xyz=_hole(),
        contact_force_n=_zero_f(), control_dt_s=0.01, timestamp_ns=12_000_000,
        peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel, substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    assert r1.stage == STAGE_ABORT and "abrupt_timestep_jump" in (r1.abort_reason or "")


def test_variable_smooth_timestep_preserves_physical_velocity_and_bounds() -> None:
    hx, hy, hz = _hole()
    pos = np.array([hx, hy, hz + 0.008], dtype=np.float32)
    vel = np.zeros((3,), dtype=np.float32)
    c = _test_only_ctrl(descent_acceleration_limit_m_s2=1.0, max_dt_jump_ratio=2.0)
    dts = [0.005, 0.008, 0.010, 0.012, 0.010, 0.006, 0.005]
    r = c.step(
        step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole(), contact_force_n=_zero_f(),
        control_dt_s=0.005, timestamp_ns=5_000_000, peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel,
        substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    ts = 5_000_000
    for idx, dt in enumerate(dts, start=1):
        ts += int(round(dt * 1e9))
        r = c.step(
            step_idx=idx, q_curr=r.q_target, hole_center_xyz=_hole(), contact_force_n=_zero_f(),
            control_dt_s=dt, timestamp_ns=ts, peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel,
            substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
        )
        assert not r.rejected
        assert abs(r.commanded_descent_velocity_m_s) <= 0.01 + 1e-6


def test_duration_timeout_and_contact_hold_duration_are_time_based() -> None:
    hx, hy, hz = _hole()
    pos = np.array([hx, hy, hz + 0.008], dtype=np.float32)
    vel = np.zeros((3,), dtype=np.float32)
    c = _test_only_ctrl(descent_velocity_m_s=0.001, max_descent_duration_s=0.05, max_descent_steps=1000)
    r = c.step(
        step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole(),
        contact_force_n=_zero_f(), control_dt_s=0.01, timestamp_ns=10_000_000,
        peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel, substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    ts = 10_000_000
    for i in range(1, 10):
        ts += 10_000_000
        r = c.step(
            step_idx=i, q_curr=r.q_target, hole_center_xyz=_hole(),
            contact_force_n=_zero_f(), control_dt_s=0.01, timestamp_ns=ts,
            peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel, substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
        )
        if r.stage == STAGE_SAFE_RETRACTION:
            break
    assert r.stage == STAGE_SAFE_RETRACTION
    assert r.termination_reason == "descent_duration_timeout_no_contact"


def test_contact_terminates_descent_holds_by_duration_and_retracts() -> None:
    hx, hy, hz = _hole()
    pos = np.array([hx, hy, hz + 0.008], dtype=np.float32)
    vel = np.zeros((3,), dtype=np.float32)
    c = _test_only_ctrl(contact_hold_duration_s=0.02, retract_velocity_m_s=0.05)
    r = c.step(
        step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole(),
        contact_force_n=_zero_f(), control_dt_s=0.01, timestamp_ns=10_000_000,
        peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel, substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    r = c.step(
        step_idx=1, q_curr=r.q_target, hole_center_xyz=_hole(),
        contact_force_n=_zero_f(), control_dt_s=0.01, timestamp_ns=20_000_000,
        peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel, substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    assert r.stage == STAGE_CONTROLLED_DESCENT
    r = c.step(
        step_idx=2, q_curr=r.q_target, hole_center_xyz=_hole(),
        contact_force_n=np.array([0.0, 0.0, 2.0], dtype=np.float32),
        control_dt_s=0.01, timestamp_ns=30_000_000, peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel,
        substep_force_norms_n=_subs(2.0), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    assert r.stage == STAGE_CONTACT_DETECTION and r.commanded_cartesian_delta_m == (0.0, 0.0, 0.0)
    r = c.step(
        step_idx=3, q_curr=r.q_target, hole_center_xyz=_hole(),
        contact_force_n=np.array([0.0, 0.0, 2.0], dtype=np.float32),
        control_dt_s=0.01, timestamp_ns=40_000_000, peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel,
        substep_force_norms_n=_subs(2.0), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    assert r.stage == STAGE_CONTACT_HOLD
    r = c.step(
        step_idx=4, q_curr=r.q_target, hole_center_xyz=_hole(),
        contact_force_n=np.array([0.0, 0.0, 2.0], dtype=np.float32),
        control_dt_s=0.01, timestamp_ns=50_000_000, peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel,
        substep_force_norms_n=_subs(2.0), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    assert r.stage == STAGE_CONTACT_HOLD
    r = c.step(
        step_idx=5, q_curr=r.q_target, hole_center_xyz=_hole(),
        contact_force_n=np.array([0.0, 0.0, 2.0], dtype=np.float32),
        control_dt_s=0.01, timestamp_ns=60_000_000, peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel,
        substep_force_norms_n=_subs(2.0), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    assert r.stage == STAGE_SAFE_RETRACTION
    r = c.step(
        step_idx=6, q_curr=r.q_target, hole_center_xyz=_hole(),
        contact_force_n=_zero_f(), control_dt_s=0.01, timestamp_ns=70_000_000,
        peg_tip_pos_m=np.array([hx, hy, hz + 0.008], dtype=np.float32), peg_tip_velocity_m_s=vel,
        substep_force_norms_n=_subs(), peg_quat_wxyz=DOWN_QUAT_WXYZ,
    )
    assert r.stage == STAGE_COMPLETE and r.diagnostic_accepted is True


def test_isolation_and_prior_configs_unchanged() -> None:
    assert CONTROLLER_VERSION_V1 in ALLOWED_CONTROLLER_VERSIONS
    assert CONTROLLER_VERSION_V2 in ALLOWED_CONTROLLER_VERSIONS
    assert CONTROLLER_VERSION_V2_1 in ALLOWED_CONTROLLER_VERSIONS
    assert "probe1_contact_touch_diagnostic_ac32s_v1.0" not in ALLOWED_CONTROLLER_VERSIONS

    c32 = hashlib.sha256(json.dumps(json.loads(AC32_CFG.read_text(encoding="utf-8")), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    c32r = hashlib.sha256(json.dumps(json.loads(AC32R_CFG.read_text(encoding="utf-8")), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert c32 == "b3b7afdea2b276c2bf09bc57671360d08b5fdfbec997258da6b2fe673ab894c3"
    assert c32r == "af00f7230699c1733de26ec3c5977f22c32d3b5d5d1b3c529b055cfae13734d7"

    s_cfg = json.loads(AC32S_CFG.read_text(encoding="utf-8"))
    assert s_cfg["status"] == "READY_FOR_AC33_ENGINEERING_REVIEW"
    assert s_cfg["owner_approved"] is False
    assert s_cfg["training_permitted"] == 0
    assert s_cfg["execution_authorized"] == 0
    assert s_cfg["persistence_enabled"] == 0
    assert all(v is None for v in s_cfg["proposed_parameters_unapproved"].values())
    for k in s_cfg["proposed_parameters_unapproved"]:
        assert AC32S_PARAMETER_APPROVAL_STATUS[k] == "REQUIRES_ENGINEERING_APPROVAL"
