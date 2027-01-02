"""AC.33R1 remediation tests verifying D1, D2, and D3 directly on AC.32S controller."""

from __future__ import annotations

import math

import numpy as np
import pytest

from probe1_3d.franka_contact_touch_diagnostic_ac32s import (
    STAGE_ABORT,
    FrankaContactTouchDiagnosticAC32S,
    validate_peg_quat_wxyz_downward,
)
from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD

DOWN_QUAT = (0.0, 1.0, 0.0, 0.0)


def _valid_kwargs() -> dict[str, object]:
    return {
        "contact_force_threshold_n": 0.5,
        "abort_force_threshold_n": 25.0,
        "descent_velocity_m_s": 0.01,
        "max_descent_velocity_m_s": 0.02,
        "descent_acceleration_limit_m_s2": 0.10,
        "descent_step_limit_m": 0.002,
        "retract_velocity_m_s": 0.02,
        "retract_clearance_m": 0.008,
        "max_dt_jump_ratio": 2.0,
        "max_descent_duration_s": 1.0,
        "max_descent_steps": 100,
        "contact_hold_duration_s": 0.05,
        "max_below_rim_m": 0.0,
        "descent_requires_fine_alignment": False,
        "expected_substeps_per_control": 5,
    }


def test_d1_direct_constructor_rejects_missing_or_null_parameters() -> None:
    with pytest.raises(TypeError):
        FrankaContactTouchDiagnosticAC32S()  # type: ignore[call-arg]

    for key in list(_valid_kwargs().keys()):
        kw = _valid_kwargs()
        kw[key] = None
        with pytest.raises(ValueError, match=key):
            FrankaContactTouchDiagnosticAC32S(**kw)  # type: ignore[arg-type]


def test_d1_rejects_nonfinite_and_invalid_parameter_values() -> None:
    kw = _valid_kwargs()
    kw["abort_force_threshold_n"] = 0.5  # must exceed contact_force_threshold_n
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32S(**kw)  # type: ignore[arg-type]

    kw2 = _valid_kwargs()
    kw2["descent_velocity_m_s"] = math.nan
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32S(**kw2)  # type: ignore[arg-type]


def test_d2_missing_or_malformed_substep_force_telemetry_aborts_fail_closed() -> None:
    pos = np.array([0.45, 0.0, 0.043], dtype=np.float32)
    vel = np.zeros((3,), dtype=np.float32)

    for bad_subs in [None, [], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0, 0.0], [0.0, math.nan, 0.0, 0.0, 0.0]]:
        ctrl = FrankaContactTouchDiagnosticAC32S(**_valid_kwargs())  # type: ignore[arg-type]
        res = ctrl.step(
            step_idx=0,
            q_curr=FRANKA_HOME_Q_RAD.copy(),
            hole_center_xyz=(0.45, 0.0, 0.035),
            contact_force_n=np.zeros((3,), dtype=np.float32),
            control_dt_s=0.01,
            timestamp_ns=10_000_000,
            substep_force_norms_n=bad_subs,
            peg_quat_wxyz=DOWN_QUAT,
            peg_tip_pos_m=pos,
            peg_tip_velocity_m_s=vel,
        )
        assert res.stage == STAGE_ABORT and res.rejected is True


def test_d2_interstep_substep_peak_triggers_abort_even_when_control_force_is_zero() -> None:
    ctrl = FrankaContactTouchDiagnosticAC32S(**_valid_kwargs())  # type: ignore[arg-type]
    pos = np.array([0.45, 0.0, 0.043], dtype=np.float32)
    vel = np.zeros((3,), dtype=np.float32)
    res = ctrl.step(
        step_idx=0,
        q_curr=FRANKA_HOME_Q_RAD.copy(),
        hole_center_xyz=(0.45, 0.0, 0.035),
        contact_force_n=np.zeros((3,), dtype=np.float32),  # 100 Hz sample reads 0 N
        control_dt_s=0.01,
        timestamp_ns=10_000_000,
        substep_force_norms_n=[0.0, 0.0, 32.5, 0.0, 0.0],  # 500 Hz spike!
        peg_quat_wxyz=DOWN_QUAT,
        peg_tip_pos_m=pos,
        peg_tip_velocity_m_s=vel,
    )
    assert res.stage == STAGE_ABORT
    assert res.rejected is True
    assert "force_threshold_abort" in (res.abort_reason or "")


def test_d3_orientation_guard_enforced_inside_controller_without_harness() -> None:
    pos = np.array([0.45, 0.0, 0.043], dtype=np.float32)
    vel = np.zeros((3,), dtype=np.float32)

    bad_quats = [
        None,
        (1.0, 0.0, 0.0),  # wrong length
        (math.nan, 1.0, 0.0, 0.0),  # non-finite
        (0.0, 2.0, 0.0, 0.0),  # unnormalized
        (1.0, 0.0, 0.0, 0.0),  # identity -> pointing UP (+Z)
    ]
    for q in bad_quats:
        ok, err = validate_peg_quat_wxyz_downward(q)
        assert ok is False and err is not None
        ctrl = FrankaContactTouchDiagnosticAC32S(**_valid_kwargs())  # type: ignore[arg-type]
        res = ctrl.step(
            step_idx=0,
            q_curr=FRANKA_HOME_Q_RAD.copy(),
            hole_center_xyz=(0.45, 0.0, 0.035),
            contact_force_n=np.zeros((3,), dtype=np.float32),
            control_dt_s=0.01,
            timestamp_ns=10_000_000,
            substep_force_norms_n=[0.0] * 5,
            peg_quat_wxyz=q,
            peg_tip_pos_m=pos,
            peg_tip_velocity_m_s=vel,
        )
        assert res.stage == STAGE_ABORT and res.rejected is True
        assert res.commanded_cartesian_delta_m == (0.0, 0.0, 0.0)


def test_d3_orientation_becoming_invalid_during_descent_aborts_immediately() -> None:
    ctrl = FrankaContactTouchDiagnosticAC32S(**_valid_kwargs())  # type: ignore[arg-type]
    pos = np.array([0.45, 0.0, 0.043], dtype=np.float32)
    vel = np.zeros((3,), dtype=np.float32)
    r0 = ctrl.step(
        step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=(0.45, 0.0, 0.035),
        contact_force_n=np.zeros((3,), dtype=np.float32), control_dt_s=0.01, timestamp_ns=10_000_000,
        substep_force_norms_n=[0.0] * 5, peg_quat_wxyz=DOWN_QUAT, peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel,
    )
    assert not r0.rejected
    r1 = ctrl.step(
        step_idx=1, q_curr=r0.q_target, hole_center_xyz=(0.45, 0.0, 0.035),
        contact_force_n=np.zeros((3,), dtype=np.float32), control_dt_s=0.01, timestamp_ns=20_000_000,
        substep_force_norms_n=[0.0] * 5, peg_quat_wxyz=(1.0, 0.0, 0.0, 0.0), peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel,
    )
    assert r1.stage == STAGE_ABORT and "peg_not_pointing_down" in (r1.abort_reason or "")
