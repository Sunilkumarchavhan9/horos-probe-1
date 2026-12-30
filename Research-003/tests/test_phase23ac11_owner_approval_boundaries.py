"""Phase 2.3AC.11 — Owner-approval boundary audit integration tests.

Proves that NO unapproved, proposed, inferred, or default threshold can silently
produce a PASS gate result or a QUALIFIED episode verdict.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from probe1_world_model.phase21_episode_collector import (
    CONTROLLER_V2_1_EXPECTED_SHA256,
    CONTROLLER_VERSION_V2_1,
)
from probe1_world_model.phase23ac8_qualification_spec import (
    DEFAULT_STAGE_ALTITUDE_ERROR_LIMITS_M,
    PHASE23AC8_QUALIFICATION_SPEC,
    FullEpisodeQualificationSpec,
    evaluate_full_episode_qualification,
)


def _approved_spec(**overrides: Any) -> FullEpisodeQualificationSpec:
    defaults: Dict[str, Any] = {
        "min_required_insertion_depth_m": 0.0175,
        "approved_min_stable_insertion_frames": 3,
        "max_allowed_contact_force_n": 25.0,
        "approved_sustained_force_min_duration_s": 0.02,
        "max_allowed_peak_contact_force_n": 50.0,
        "max_allowed_force_impulse_ns": 5.0,
        "max_allowed_altitude_error_m": 0.050,
    }
    defaults.update(overrides)
    return FullEpisodeQualificationSpec(**defaults)


def _base_report(frames: List[Dict[str, Any]] | None = None) -> Dict[str, Any]:
    rep: Dict[str, Any] = {
        "controller_version": CONTROLLER_VERSION_V2_1,
        "controller_implementation_sha256": CONTROLLER_V2_1_EXPECTED_SHA256,
        "training_occurred": False,
        "completed_control_steps": 400,
        "physics_substeps_executed": 2000,
        "observation_frame_count": 80,
        "scene_integrity_pre": {"SCENE_INTEGRITY_VERIFIED": True},
        "scene_integrity_post": {"SCENE_INTEGRITY_VERIFIED": True},
        "abort_frame_snapshot": None,
        "shutdown_mode": "GRACEFUL",
    }
    if frames is not None:
        rep["telemetry_frames"] = frames
    return rep


def _valid_frames(count: int = 5) -> List[Dict[str, Any]]:
    return [
        {
            "peg_tip_position_m": [0.4926, -0.01173, 0.015],
            "hole_relative_position_m": [0.0001, 0.0001, -0.020],
            "peg_pointing_down_in_world": True,
            "contact_force_n": [0.0, 0.0, 2.0],
            "task_stage": "insertion",
            "target_altitude_m": 0.015,
            "dt_s": 0.01,
        }
        for _ in range(count)
    ]


@pytest.mark.parametrize(
    "missing_field,expected_gate",
    [
        ("min_required_insertion_depth_m", "insertion_depth_gate"),
        ("approved_min_stable_insertion_frames", "insertion_depth_gate"),
        ("max_allowed_contact_force_n", "contact_force_sustained_gate"),
        ("approved_sustained_force_min_duration_s", "contact_force_sustained_gate"),
        ("max_allowed_peak_contact_force_n", "contact_force_peak_gate"),
        ("max_allowed_force_impulse_ns", "contact_force_impulse_gate"),
        ("max_allowed_altitude_error_m", "altitude_error_gate"),
    ],
)
def test_every_unapproved_threshold_blocks_qualification(
    missing_field: str, expected_gate: str
) -> None:
    spec = _approved_spec(**{missing_field: None})
    res = evaluate_full_episode_qualification(_base_report(_valid_frames(5)), spec)
    assert res["verdict"] == "PENDING_OWNER_THRESHOLDS"
    assert res["verdict"] != "QUALIFIED"
    gate = next(g for g in res["gates"] if g["gate_name"] == expected_gate)
    assert gate["status"] == "REQUIRES_OWNER_APPROVAL"
    assert gate["owner_approval_pending"] is True


def test_default_spec_has_zero_approved_owner_thresholds() -> None:
    spec = PHASE23AC8_QUALIFICATION_SPEC
    assert spec.min_required_insertion_depth_m is None
    assert spec.approved_min_stable_insertion_frames is None
    assert spec.max_allowed_contact_force_n is None
    assert spec.approved_sustained_force_min_duration_s is None
    assert spec.max_allowed_peak_contact_force_n is None
    assert spec.max_allowed_force_impulse_ns is None
    assert spec.max_allowed_altitude_error_m is None
    assert spec.approved_stage_altitude_error_limits_m is None
    assert spec.training_permitted == 0


def test_stage_altitude_defaults_cannot_produce_pass() -> None:
    spec = _approved_spec(
        max_allowed_altitude_error_m=None,
        approved_stage_altitude_error_limits_m=None,
    )
    res = evaluate_full_episode_qualification(_base_report(_valid_frames(5)), spec)
    assert res["verdict"] == "PENDING_OWNER_THRESHOLDS"
    alt_gate = next(g for g in res["gates"] if g["gate_name"] == "altitude_error_gate")
    assert alt_gate["status"] == "REQUIRES_OWNER_APPROVAL"

    # Unapproved stage key inside an otherwise approved stage dict also requires approval.
    spec_partial = _approved_spec(
        max_allowed_altitude_error_m=None,
        approved_stage_altitude_error_limits_m={"approach": DEFAULT_STAGE_ALTITUDE_ERROR_LIMITS_M["approach"]},
    )
    res_partial = evaluate_full_episode_qualification(_base_report(_valid_frames(5)), spec_partial)
    assert res_partial["verdict"] == "PENDING_OWNER_THRESHOLDS"
    alt_partial = next(g for g in res_partial["gates"] if g["gate_name"] == "altitude_error_gate")
    assert alt_partial["status"] == "REQUIRES_OWNER_APPROVAL"


def test_sustained_duration_cannot_silently_become_active() -> None:
    spec = _approved_spec(
        max_allowed_contact_force_n=25.0,
        approved_sustained_force_min_duration_s=None,
        sustained_force_min_duration_s=0.02,
    )
    res = evaluate_full_episode_qualification(_base_report(_valid_frames(5)), spec)
    assert res["verdict"] == "PENDING_OWNER_THRESHOLDS"
    sus_gate = next(g for g in res["gates"] if g["gate_name"] == "contact_force_sustained_gate")
    assert sus_gate["status"] == "REQUIRES_OWNER_APPROVAL"


def test_peak_and_sustained_thresholds_remain_distinct() -> None:
    spec = _approved_spec(
        max_allowed_contact_force_n=25.0,
        max_allowed_peak_contact_force_n=None,
    )
    res = evaluate_full_episode_qualification(_base_report(_valid_frames(5)), spec)
    assert res["verdict"] == "PENDING_OWNER_THRESHOLDS"
    pk_gate = next(g for g in res["gates"] if g["gate_name"] == "contact_force_peak_gate")
    sus_gate = next(g for g in res["gates"] if g["gate_name"] == "contact_force_sustained_gate")
    assert pk_gate["status"] == "REQUIRES_OWNER_APPROVAL"
    assert sus_gate["status"] == "PASS"


def test_impulse_metric_definition_and_missing_dt_fails_closed() -> None:
    frames = _valid_frames(5)
    del frames[2]["dt_s"]
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "BLOCKED_MISSING_TELEMETRY"
    imp_gate = next(g for g in res["gates"] if g["gate_name"] == "contact_force_impulse_gate")
    assert imp_gate["status"] == "BLOCKED_MISSING_TELEMETRY"
    assert "accumulated_force_magnitude_integral" in imp_gate["metric_definition"]
    sus_gate = next(g for g in res["gates"] if g["gate_name"] == "contact_force_sustained_gate")
    assert sus_gate["status"] == "BLOCKED_MISSING_TELEMETRY"


def test_missing_orientation_and_insertion_measurements_fail_closed() -> None:
    frames = _valid_frames(5)
    del frames[1]["peg_pointing_down_in_world"]
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "BLOCKED_MISSING_TELEMETRY"
    ins_gate = next(g for g in res["gates"] if g["gate_name"] == "insertion_depth_gate")
    assert ins_gate["status"] == "BLOCKED_MISSING_TELEMETRY"

    frames_bad_orient = _valid_frames(5)
    frames_bad_orient[1]["peg_pointing_down_in_world"] = "true"  # non-boolean rejected
    res2 = evaluate_full_episode_qualification(_base_report(frames_bad_orient), _approved_spec())
    assert res2["verdict"] == "BLOCKED_MISSING_TELEMETRY"


def test_complete_approved_thresholds_produce_qualified_when_all_pass() -> None:
    res = evaluate_full_episode_qualification(_base_report(_valid_frames(5)), _approved_spec())
    assert res["verdict"] == "QUALIFIED"
    assert res["hard_gates_passed"] is True
    assert res["owner_approval_pending"] == []
    assert all(g["status"] == "PASS" for g in res["gates"])


def test_any_failed_mandatory_gate_prevents_qualified() -> None:
    frames = _valid_frames(5)
    frames[0]["peg_pointing_down_in_world"] = False
    frames[1]["peg_pointing_down_in_world"] = False
    frames[2]["peg_pointing_down_in_world"] = False
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "FAIL"
    assert res["hard_gates_passed"] is False
