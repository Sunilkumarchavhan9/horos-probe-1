"""Offline unit tests for AC.32 Controlled Contact-Touch Diagnostic."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from probe1_3d.franka_contact_touch_diagnostic_ac32 import (
    STAGE_ABORT,
    STAGE_ALIGNMENT,
    STAGE_APPROACH,
    STAGE_COMPLETE,
    STAGE_CONTACT_DETECTION,
    STAGE_CONTACT_HOLD,
    STAGE_CONTROLLED_DESCENT,
    STAGE_SAFE_RETRACTION,
    FrankaContactTouchDiagnosticAC32,
)
from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)
from probe1_world_model.phase23ac32_force_telemetry_analysis import (
    analyze_force_telemetry_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "Research-003" / "configs" / "phase23ac32_contact_touch_01.json"


def _hole_xyz() -> tuple[float, float, float]:
    return (0.45, 0.0, 0.035)


def _zero_force() -> np.ndarray:
    return np.zeros((3,), dtype=np.float32)


def _substeps(val: float = 0.0, count: int = 5) -> list[float]:
    return [val] * count


def test_full_happy_path_stage_transitions_and_safe_retraction() -> None:
    ctrl = FrankaContactTouchDiagnosticAC32(contact_hold_steps=3, max_descent_steps=20)
    hx, hy, hz = _hole_xyz()
    q = FRANKA_HOME_Q_RAD.copy()

    # Step 0: far away -> APPROACH
    r0 = ctrl.step(
        step_idx=0,
        q_curr=q,
        hole_center_xyz=_hole_xyz(),
        contact_force_n=_zero_force(),
        timestamp_ns=10_000_000,
        peg_tip_pos_m=np.array([hx + 0.05, hy, hz + 0.04], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
        substep_force_norms_n=_substeps(0.0),
    )
    assert r0.stage == STAGE_APPROACH and not r0.rejected

    # Step 1: within coarse alignment -> ALIGNMENT
    r1 = ctrl.step(
        step_idx=1,
        q_curr=r0.q_target,
        hole_center_xyz=_hole_xyz(),
        contact_force_n=_zero_force(),
        timestamp_ns=20_000_000,
        peg_tip_pos_m=np.array([hx + 0.002, hy, hz + 0.015], dtype=np.float32),
        peg_tip_velocity_m_s=np.array([0.05, 0.0, 0.0], dtype=np.float32),  # unsettled
        substep_force_norms_n=_substeps(0.0),
    )
    assert r1.stage == STAGE_ALIGNMENT and not r1.rejected

    # Step 2: aligned & settled -> CONTROLLED_DESCENT
    r2 = ctrl.step(
        step_idx=2,
        q_curr=r1.q_target,
        hole_center_xyz=_hole_xyz(),
        contact_force_n=_zero_force(),
        timestamp_ns=30_000_000,
        peg_tip_pos_m=np.array([hx + 0.002, hy, hz + 0.008], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
        substep_force_norms_n=_substeps(0.0),
    )
    assert r2.stage == STAGE_CONTROLLED_DESCENT
    assert r2.commanded_cartesian_delta_m[2] < 0.0

    # Step 3: contact detected -> CONTACT_DETECTION (stops downward motion)
    r3 = ctrl.step(
        step_idx=3,
        q_curr=r2.q_target,
        hole_center_xyz=_hole_xyz(),
        contact_force_n=np.array([0.0, 0.0, 1.5], dtype=np.float32),
        timestamp_ns=40_000_000,
        peg_tip_pos_m=np.array([hx + 0.002, hy, hz + 0.001], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
        substep_force_norms_n=_substeps(1.5),
    )
    assert r3.stage == STAGE_CONTACT_DETECTION
    assert r3.contact_detected is True
    assert r3.commanded_cartesian_delta_m == (0.0, 0.0, 0.0)

    # Step 4..6: CONTACT_HOLD (3 steps)
    last = r3
    ts = 40_000_000
    for i in range(4, 7):
        ts += 10_000_000
        last = ctrl.step(
            step_idx=i,
            q_curr=last.q_target,
            hole_center_xyz=_hole_xyz(),
            contact_force_n=np.array([0.0, 0.0, 1.2], dtype=np.float32),
            timestamp_ns=ts,
            peg_tip_pos_m=np.array([hx + 0.002, hy, hz + 0.001], dtype=np.float32),
            peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
            substep_force_norms_n=_substeps(1.2),
        )
        assert last.stage == STAGE_CONTACT_HOLD
        assert last.contact_confirmed is True

    # Step 7: transitions to SAFE_RETRACTION (moves upward)
    r7 = ctrl.step(
        step_idx=7,
        q_curr=last.q_target,
        hole_center_xyz=_hole_xyz(),
        contact_force_n=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        timestamp_ns=ts + 10_000_000,
        peg_tip_pos_m=np.array([hx + 0.002, hy, hz + 0.001], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
        substep_force_norms_n=_substeps(1.0),
    )
    assert r7.stage == STAGE_SAFE_RETRACTION
    assert r7.commanded_cartesian_delta_m[2] > 0.0

    # Step 8: reaches retract clearance -> COMPLETE
    r8 = ctrl.step(
        step_idx=8,
        q_curr=r7.q_target,
        hole_center_xyz=_hole_xyz(),
        contact_force_n=_zero_force(),
        timestamp_ns=ts + 20_000_000,
        peg_tip_pos_m=np.array([hx + 0.002, hy, hz + 0.008], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
        substep_force_norms_n=_substeps(0.0),
    )
    assert r8.stage == STAGE_COMPLETE
    assert r8.diagnostic_accepted is True
    assert not r8.rejected


def test_force_threshold_abort_on_control_and_substep_peak() -> None:
    ctrl = FrankaContactTouchDiagnosticAC32(abort_force_threshold_n=25.0)
    hx, hy, hz = _hole_xyz()
    res = ctrl.step(
        step_idx=0,
        q_curr=FRANKA_HOME_Q_RAD.copy(),
        hole_center_xyz=_hole_xyz(),
        contact_force_n=np.array([0.0, 0.0, 2.0], dtype=np.float32),
        timestamp_ns=10_000_000,
        peg_tip_pos_m=np.array([hx, hy, hz + 0.005], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
        substep_force_norms_n=[1.0, 2.0, 30.0, 2.0, 1.0],
    )
    assert res.stage == STAGE_ABORT
    assert res.rejected is True
    assert res.abort_reason is not None and "force_threshold_abort" in res.abort_reason


def test_max_descent_envelope_and_no_contact_safe_retraction() -> None:
    ctrl = FrankaContactTouchDiagnosticAC32(max_below_rim_m=0.0, max_descent_steps=40)
    hx, hy, hz = _hole_xyz()
    q = FRANKA_HOME_Q_RAD.copy()
    r1 = ctrl.step(
        step_idx=0, q_curr=q, hole_center_xyz=_hole_xyz(), contact_force_n=_zero_force(),
        timestamp_ns=10_000_000, peg_tip_pos_m=np.array([hx, hy, hz + 0.008], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    r2 = ctrl.step(
        step_idx=1, q_curr=r1.q_target, hole_center_xyz=_hole_xyz(), contact_force_n=_zero_force(),
        timestamp_ns=20_000_000, peg_tip_pos_m=np.array([hx, hy, hz + 0.008], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    assert r2.stage == STAGE_CONTROLLED_DESCENT
    r3 = ctrl.step(
        step_idx=2, q_curr=r2.q_target, hole_center_xyz=_hole_xyz(), contact_force_n=_zero_force(),
        timestamp_ns=30_000_000, peg_tip_pos_m=np.array([hx, hy, hz], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    assert r3.stage == STAGE_SAFE_RETRACTION
    assert r3.termination_reason == "no_contact_envelope_reached"
    assert r3.contact_detected is False
    r4 = ctrl.step(
        step_idx=3, q_curr=r3.q_target, hole_center_xyz=_hole_xyz(), contact_force_n=_zero_force(),
        timestamp_ns=40_000_000, peg_tip_pos_m=np.array([hx, hy, hz + 0.008], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    assert r4.stage == STAGE_COMPLETE
    assert r4.diagnostic_accepted is False


def test_contact_timeout_triggers_safe_retraction() -> None:
    ctrl = FrankaContactTouchDiagnosticAC32(max_descent_steps=2)
    hx, hy, hz = _hole_xyz()
    q = FRANKA_HOME_Q_RAD.copy()
    r = ctrl.step(
        step_idx=0, q_curr=q, hole_center_xyz=_hole_xyz(), contact_force_n=_zero_force(),
        timestamp_ns=10_000_000, peg_tip_pos_m=np.array([hx, hy, hz + 0.008], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    r = ctrl.step(
        step_idx=1, q_curr=r.q_target, hole_center_xyz=_hole_xyz(), contact_force_n=_zero_force(),
        timestamp_ns=20_000_000, peg_tip_pos_m=np.array([hx, hy, hz + 0.008], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    assert r.stage == STAGE_CONTROLLED_DESCENT
    r = ctrl.step(
        step_idx=2, q_curr=r.q_target, hole_center_xyz=_hole_xyz(), contact_force_n=_zero_force(),
        timestamp_ns=30_000_000, peg_tip_pos_m=np.array([hx, hy, hz + 0.007], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    assert r.stage == STAGE_CONTROLLED_DESCENT
    r = ctrl.step(
        step_idx=3, q_curr=r.q_target, hole_center_xyz=_hole_xyz(), contact_force_n=_zero_force(),
        timestamp_ns=40_000_000, peg_tip_pos_m=np.array([hx, hy, hz + 0.006], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    assert r.stage == STAGE_SAFE_RETRACTION
    assert r.termination_reason == "contact_timeout_no_contact"


def test_invalid_force_missing_substeps_and_bad_timestamps_fail_closed() -> None:
    hx, hy, hz = _hole_xyz()
    pos = np.array([hx, hy, hz + 0.02], dtype=np.float32)
    vel = np.zeros((3,), dtype=np.float32)

    # Invalid contact force sensor flag
    c1 = FrankaContactTouchDiagnosticAC32()
    assert c1.step(step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole_xyz(),
                   contact_force_n=_zero_force(), contact_sensor_valid=False,
                   peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel).stage == STAGE_ABORT

    # NaN force
    c2 = FrankaContactTouchDiagnosticAC32()
    assert c2.step(step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole_xyz(),
                   contact_force_n=np.array([math.nan, 0.0, 0.0], dtype=np.float32),
                   peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel).stage == STAGE_ABORT

    # Missing substep telemetry (only 3 instead of 5)
    c3 = FrankaContactTouchDiagnosticAC32()
    res3 = c3.step(step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole_xyz(),
                   contact_force_n=_zero_force(), substep_force_norms_n=[0.0, 0.0, 0.0],
                   peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel)
    assert res3.stage == STAGE_ABORT and "missing_substep_telemetry" in (res3.abort_reason or "")

    # Non-monotonic timestamp
    c4 = FrankaContactTouchDiagnosticAC32()
    assert not c4.step(step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole_xyz(),
                       contact_force_n=_zero_force(), timestamp_ns=20_000_000,
                       peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel).rejected
    res4 = c4.step(step_idx=1, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole_xyz(),
                   contact_force_n=_zero_force(), timestamp_ns=20_000_000,
                   peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel)
    assert res4.stage == STAGE_ABORT and "non_monotonic_timestamp" in (res4.abort_reason or "")


def test_deterministic_controller_behavior() -> None:
    hx, hy, hz = _hole_xyz()
    pos = np.array([hx + 0.02, hy - 0.01, hz + 0.03], dtype=np.float32)
    vel = np.zeros((3,), dtype=np.float32)
    c_a = FrankaContactTouchDiagnosticAC32()
    c_b = FrankaContactTouchDiagnosticAC32()
    ra = c_a.step(step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole_xyz(),
                  contact_force_n=_zero_force(), timestamp_ns=10_000_000,
                  peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel, substep_force_norms_n=_substeps(0.0))
    rb = c_b.step(step_idx=0, q_curr=FRANKA_HOME_Q_RAD.copy(), hole_center_xyz=_hole_xyz(),
                  contact_force_n=_zero_force(), timestamp_ns=10_000_000,
                  peg_tip_pos_m=pos, peg_tip_velocity_m_s=vel, substep_force_norms_n=_substeps(0.0))
    assert ra.stage == rb.stage
    assert ra.commanded_cartesian_delta_m == rb.commanded_cartesian_delta_m
    assert np.array_equal(ra.q_target, rb.q_target)


def test_force_analyzer_detects_frame_mismatch_and_historical_spike() -> None:
    substep_payload = {
        "schema_version": "probe1_p23p_single_episode_v1.1",
        "episode_id": "unit_test_substeps",
        "telemetry_frames": [
            {
                "control_step_idx": 0,
                "task_stage": "contact",
                "peg_tip_position_m": [0.45, 0.0, 0.0354],
                "substep_contact_forces": [
                    {
                        "simulation_step": 1,
                        "timestamp_ns": 2_000_000,
                        "dt_s": 0.002,
                        "status": "AVAILABLE",
                        "coordinate_frame": "local_bad",
                        "units": "N",
                        "contact_force_n": [0.0, 0.0, 496.85],
                        "filter_names": ["wall_pos_x", "wall_neg_x", "wall_pos_y", "wall_neg_y"],
                        "per_filter_norms_n": [496.85, 0.0, 0.0, 0.0],
                    }
                ],
            }
        ],
    }
    report = analyze_force_telemetry_payload(substep_payload)
    assert report["frame_mismatch_count"] == 1
    assert report["spike_count_ge_threshold"] == 1
    assert report["top_spikes"][0]["norm_n"] == pytest.approx(496.85, rel=1e-4)
    assert report["per_wall_filter_summary"]["wall_pos_x"]["nonzero_samples"] == 1


def test_frozen_ac32_config_preserves_safety_boundaries() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["status"] == "READY_FOR_OWNER_REVIEW"
    assert cfg["training_permitted"] == 0
    assert cfg["execution_authorized"] == 0
    assert cfg["persistence_enabled"] == 0
    assert cfg["dataset_writes_enabled"] is False
    assert cfg["promote_to_qualified_dataset"] is False
    assert cfg["retries"] == 0
    assert cfg["owner_approval_required_before_launch"] is True
