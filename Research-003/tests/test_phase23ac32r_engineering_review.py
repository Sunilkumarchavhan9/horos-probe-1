"""AC.32R offline validation tests: parameter bounds, runner isolation, and ep01 spike forensics."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from probe1_3d.franka_contact_touch_diagnostic_ac32 import (
    AC32_PARAMETER_APPROVAL_STATUS,
    STAGE_ABORT,
    STAGE_ALIGNMENT,
    STAGE_COMPLETE,
    STAGE_CONTACT_DETECTION,
    STAGE_CONTROLLED_DESCENT,
    FrankaContactTouchDiagnosticAC32,
)
from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_world_model.phase21_episode_collector import (
    ALLOWED_CONTROLLER_VERSIONS,
    CONTROLLER_VERSION_V1,
    CONTROLLER_VERSION_V2,
    CONTROLLER_VERSION_V2_1,
)
from probe1_world_model.phase23ac32_force_telemetry_analysis import (
    analyze_force_telemetry_file,
    analyze_force_telemetry_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
AC32_CONFIG_PATH = REPO_ROOT / "Research-003" / "configs" / "phase23ac32_contact_touch_01.json"
AC32R_CANDIDATE_PATH = REPO_ROOT / "Research-003" / "configs" / "phase23ac32r_contact_touch_candidate_01.json"
EP01_PATH = REPO_ROOT / "Research-003" / "experiments" / "phase23z_verified_ep01" / "p16_nominal_approach_01.json"

AC32_CANONICAL_SHA256 = "b3b7afdea2b276c2bf09bc57671360d08b5fdfbec997258da6b2fe673ab894c3"
EIGHT_PARAMETERS = (
    "contact_force_threshold_n",
    "abort_force_threshold_n",
    "descent_step_m",
    "max_below_rim_m",
    "max_descent_steps",
    "contact_hold_steps",
    "retract_clearance_m",
    "descent_requires_fine_alignment",
)


def _hole() -> tuple[float, float, float]:
    return (0.45, 0.0, 0.035)


def test_ac32_canonical_config_unchanged_and_sha256_verified() -> None:
    raw = json.loads(AC32_CONFIG_PATH.read_text(encoding="utf-8"))
    canon = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == AC32_CANONICAL_SHA256


def test_all_eight_parameters_remain_unapproved_in_registry_and_candidate() -> None:
    for param in EIGHT_PARAMETERS:
        assert AC32_PARAMETER_APPROVAL_STATUS[param] == "REQUIRES_ENGINEERING_APPROVAL"

    cand = json.loads(AC32R_CANDIDATE_PATH.read_text(encoding="utf-8"))
    assert cand["status"] == "READY_FOR_OWNER_DECISIONS"
    assert cand["training_permitted"] == 0
    assert cand["execution_authorized"] == 0
    assert cand["persistence_enabled"] == 0
    assert cand["owner_approved"] is False
    assert set(cand["parameter_review"].keys()) == set(EIGHT_PARAMETERS)
    for param, entry in cand["parameter_review"].items():
        assert entry["approval_status"] == "REQUIRES_ENGINEERING_APPROVAL", param


def test_parameter_validation_rejects_invalid_and_nonfinite_inputs() -> None:
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32(contact_force_threshold_n=0.0)
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32(contact_force_threshold_n=-1.0)
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32(contact_force_threshold_n=math.nan)
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32(contact_force_threshold_n=5.0, abort_force_threshold_n=5.0)
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32(descent_step_m=0.0)
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32(descent_step_m=0.002, z_step_limit_m=0.001)
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32(max_below_rim_m=-0.001)
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32(max_descent_steps=0)
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32(contact_hold_steps=0)
    with pytest.raises(ValueError):
        FrankaContactTouchDiagnosticAC32(expected_substeps_per_control=0)


def test_unexpected_contact_during_alignment_below_abort_does_not_descend_into_abort() -> None:
    ctrl = FrankaContactTouchDiagnosticAC32(
        contact_force_threshold_n=0.5,
        abort_force_threshold_n=25.0,
    )
    hx, hy, hz = _hole()
    # Enter ALIGNMENT with moderate unexpected lateral force (> 0.5 N, <= 25 N)
    r0 = ctrl.step(
        step_idx=0,
        q_curr=FRANKA_HOME_Q_RAD.copy(),
        hole_center_xyz=_hole(),
        contact_force_n=np.array([0.0, 2.0, 0.0], dtype=np.float32),
        timestamp_ns=10_000_000,
        peg_tip_pos_m=np.array([hx + 0.002, hy, hz + 0.008], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    assert r0.stage == STAGE_ALIGNMENT and not r0.rejected

    # On the next step with the same force, descent triggers CONTACT_DETECTION immediately
    r1 = ctrl.step(
        step_idx=1,
        q_curr=r0.q_target,
        hole_center_xyz=_hole(),
        contact_force_n=np.array([0.0, 2.0, 0.0], dtype=np.float32),
        timestamp_ns=20_000_000,
        peg_tip_pos_m=np.array([hx + 0.002, hy, hz + 0.008], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    assert r1.stage == STAGE_CONTROLLED_DESCENT
    r2 = ctrl.step(
        step_idx=2,
        q_curr=r1.q_target,
        hole_center_xyz=_hole(),
        contact_force_n=np.array([0.0, 2.0, 0.0], dtype=np.float32),
        timestamp_ns=30_000_000,
        peg_tip_pos_m=np.array([hx + 0.002, hy, hz + 0.007], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    assert r2.stage == STAGE_CONTACT_DETECTION
    assert r2.contact_detected is True
    assert r2.commanded_cartesian_delta_m == (0.0, 0.0, 0.0)


def test_fine_alignment_gate_blocks_descent_when_enabled() -> None:
    ctrl = FrankaContactTouchDiagnosticAC32(descent_requires_fine_alignment=True)
    hx, hy, hz = _hole()
    r0 = ctrl.step(
        step_idx=0,
        q_curr=FRANKA_HOME_Q_RAD.copy(),
        hole_center_xyz=_hole(),
        contact_force_n=np.zeros((3,), dtype=np.float32),
        timestamp_ns=10_000_000,
        peg_tip_pos_m=np.array([hx + 0.002, hy, hz + 0.008], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    assert r0.stage == STAGE_ALIGNMENT
    # 0.002 m is coarse-aligned (<= 0.004 m) but NOT fine-aligned (<= 0.0002925 m)
    r1 = ctrl.step(
        step_idx=1,
        q_curr=r0.q_target,
        hole_center_xyz=_hole(),
        contact_force_n=np.zeros((3,), dtype=np.float32),
        timestamp_ns=20_000_000,
        peg_tip_pos_m=np.array([hx + 0.002, hy, hz + 0.008], dtype=np.float32),
        peg_tip_velocity_m_s=np.zeros((3,), dtype=np.float32),
    )
    assert r1.stage == STAGE_ALIGNMENT


def test_runner_controller_registry_preserves_v1_v2_v21_without_ac32_activation() -> None:
    assert CONTROLLER_VERSION_V1 in ALLOWED_CONTROLLER_VERSIONS
    assert CONTROLLER_VERSION_V2 in ALLOWED_CONTROLLER_VERSIONS
    assert CONTROLLER_VERSION_V2_1 in ALLOWED_CONTROLLER_VERSIONS
    # AC.32 must NOT be silently wired into the live runner before owner approval.
    assert "probe1_contact_touch_diagnostic_ac32" not in ALLOWED_CONTROLLER_VERSIONS
    assert "probe1_contact_touch_diagnostic_ac32_v1.0" not in ALLOWED_CONTROLLER_VERSIONS


def test_analyzer_detects_units_mismatch_and_state_force_inconsistency() -> None:
    payload = {
        "schema_version": "probe1_p23p_single_episode_v1.0",
        "episode_id": "unit_state_consistency",
        "control_hz": 100,
        "telemetry_frames": [
            {
                "control_step_idx": 0,
                "simulation_step": 5,
                "timestamp_ns": 10_000_000,
                "task_stage": "contact",
                "peg_tip_position_m": [0.45, 0.0, 0.035],
                "contact_force_n": [0.0, 0.0, 0.0],
            }
        ],
    }
    report = analyze_force_telemetry_payload(payload)
    assert report["state_force_inconsistencies"] == 1

    sub_payload = {
        "schema_version": "probe1_p23p_single_episode_v1.1",
        "episode_id": "unit_units_mismatch",
        "telemetry_frames": [
            {
                "control_step_idx": 0,
                "task_stage": "approach",
                "peg_tip_position_m": [0.45, 0.0, 0.05],
                "substep_contact_forces": [
                    {
                        "simulation_step": 1,
                        "timestamp_ns": 2_000_000,
                        "dt_s": 0.002,
                        "status": "AVAILABLE",
                        "coordinate_frame": "world",
                        "units": "kN",
                        "contact_force_n": [0.0, 0.0, 0.0],
                        "filter_names": ["wall_pos_x", "wall_neg_x", "wall_pos_y", "wall_neg_y"],
                        "per_filter_norms_n": [0.0, 0.0, 0.0, 0.0],
                    }
                ],
            }
        ],
    }
    sub_report = analyze_force_telemetry_payload(sub_payload)
    assert sub_report["units_mismatch_count"] == 1


@pytest.mark.skipif(not EP01_PATH.exists(), reason="local untracked ep01 artifact not present")
def test_historical_ep01_velocity_to_spike_correlation_is_reproducible() -> None:
    report = analyze_force_telemetry_file(EP01_PATH)
    assert report["control_frames_total"] == 400
    assert report["nonzero_samples"] == 79
    assert report["contact_samples_ge_threshold"] == 69
    assert report["force_time_integral_ns"] == pytest.approx(7.62284, rel=1e-5)
    assert report["spike_count_ge_threshold"] == 3
    assert report["top_spikes"][0]["control_step_idx"] == 212
    assert report["top_spikes"][0]["norm_n"] == pytest.approx(496.850404, rel=1e-5)

    raw = json.loads(EP01_PATH.read_text(encoding="utf-8"))
    f210 = raw["telemetry_frames"][210]
    f211 = raw["telemetry_frames"][211]
    f212 = raw["telemetry_frames"][212]
    assert f210["peg_tip_velocity_m_s"][2] < -0.09
    assert f211["contact_force_n"] == [0.0, 0.0, 0.0]
    assert abs(f211["peg_tip_velocity_m_s"][2]) < 0.002
    assert f212["contact_force_n"][2] == pytest.approx(496.850403, rel=1e-5)
    assert f212["peg_tip_velocity_m_s"][2] > 0.0
