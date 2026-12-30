"""Phase 2.3AC.10 integration tests exercising evaluate_full_episode_qualification() end-to-end."""

from __future__ import annotations

import math
from typing import Any, Dict, List

from probe1_world_model.phase21_episode_collector import (
    CONTROLLER_V2_1_EXPECTED_SHA256,
    CONTROLLER_VERSION_V2_1,
)
from probe1_world_model.phase23ac8_qualification_spec import (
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
            "peg_tip_position_m": [0.4926, -0.01173, 0.015],  # depth = 0.020 m >= 0.0175 m
            "hole_relative_position_m": [0.0001, 0.0001, -0.020],  # radial = 0.141 mm <= 0.45 mm
            "peg_pointing_down_in_world": True,
            "contact_force_n": [0.0, 0.0, 2.0],
            "task_stage": "insertion",
            "target_altitude_m": 0.015,
            "dt_s": 0.01,
        }
        for _ in range(count)
    ]


def test_01_all_gates_pass_with_valid_synthetic_telemetry() -> None:
    res = evaluate_full_episode_qualification(_base_report(_valid_frames(5)), _approved_spec())
    assert res["verdict"] == "QUALIFIED"
    assert res["hard_gates_passed"] is True
    assert res["failures"] == []
    assert res["blocked_reasons"] == []
    assert res["owner_approval_pending"] == []


def test_02_insertion_depth_violation_fails() -> None:
    frames = _valid_frames(5)
    for f in frames:
        f["peg_tip_position_m"] = [0.4926, -0.01173, 0.034]  # depth = 0.001 m
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "FAIL"
    assert any("insertion_depth_gate" in x for x in res["failures"])


def test_03_excessive_peak_force_fails() -> None:
    frames = _valid_frames(5)
    frames[2]["contact_force_n"] = [0.0, 0.0, 60.0]  # single spike > 50 N ceiling
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "FAIL"
    assert any("contact_force_peak_gate" in x for x in res["failures"])
    # Single isolated spike is NOT classified as sustained force violation.
    sus_gate = next(g for g in res["gates"] if g["gate_name"] == "contact_force_sustained_gate")
    assert sus_gate["status"] == "PASS"


def test_04_sustained_excessive_force_fails() -> None:
    frames = _valid_frames(5)
    frames[1]["contact_force_n"] = [0.0, 0.0, 30.0]
    frames[2]["contact_force_n"] = [0.0, 0.0, 30.0]  # 0.02 s contiguous > 25 N
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "FAIL"
    assert any("contact_force_sustained_gate" in x for x in res["failures"])


def test_05_impulse_exposure_violation_fails() -> None:
    frames = _valid_frames(5)
    for f in frames:
        f["contact_force_n"] = [0.0, 0.0, 20.0]
        f["dt_s"] = 0.1  # total impulse = 5 * 20 * 0.1 = 10 N*s > 5 N*s
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec(max_allowed_force_impulse_ns=5.0))
    assert res["verdict"] == "FAIL"
    assert any("contact_force_impulse_gate" in x for x in res["failures"])


def test_06_altitude_error_violation_fails() -> None:
    frames = _valid_frames(5)
    frames[0]["target_altitude_m"] = 0.080  # error = 0.065 m > 0.050 m
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "FAIL"
    assert any("altitude_error_gate" in x for x in res["failures"])


def test_07_missing_force_telemetry_blocks() -> None:
    frames = _valid_frames(5)
    frames[2]["contact_force_n"] = None
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "BLOCKED_MISSING_TELEMETRY"
    assert res["hard_gates_passed"] is False


def test_08_missing_insertion_geometry_blocks() -> None:
    frames = _valid_frames(5)
    frames[0].pop("hole_relative_position_m")
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "BLOCKED_MISSING_TELEMETRY"
    assert any("insertion_depth_gate" in x for x in res["blocked_reasons"])


def test_09_missing_altitude_stage_blocks() -> None:
    frames = _valid_frames(5)
    frames[0]["task_stage"] = ""
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "BLOCKED_MISSING_TELEMETRY"
    assert any("altitude_error_gate" in x for x in res["blocked_reasons"])


def test_10_nan_and_inf_measurements_block() -> None:
    frames = _valid_frames(5)
    frames[1]["contact_force_n"] = [0.0, math.nan, 0.0]
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "BLOCKED_MISSING_TELEMETRY"

    frames2 = _valid_frames(5)
    frames2[1]["peg_tip_position_m"] = [0.4926, -0.01173, math.inf]
    res2 = evaluate_full_episode_qualification(_base_report(frames2), _approved_spec())
    assert res2["verdict"] == "BLOCKED_MISSING_TELEMETRY"


def test_11_invalid_threshold_config_blocks() -> None:
    bad_spec = _approved_spec(max_allowed_contact_force_n=40.0, max_allowed_peak_contact_force_n=25.0)
    res = evaluate_full_episode_qualification(_base_report(_valid_frames(5)), bad_spec)
    assert res["verdict"] == "BLOCKED_INVALID_THRESHOLD"
    assert res["hard_gates_passed"] is False

    bad_neg = _approved_spec(min_required_insertion_depth_m=-0.01)
    res_neg = evaluate_full_episode_qualification(_base_report(_valid_frames(5)), bad_neg)
    assert res_neg["verdict"] == "BLOCKED_INVALID_THRESHOLD"


def test_12_pending_owner_approval_remains_explicit() -> None:
    res = evaluate_full_episode_qualification(
        _base_report(_valid_frames(5)),
        FullEpisodeQualificationSpec(min_stable_insertion_frames=3),
    )
    assert res["verdict"] == "PENDING_OWNER_THRESHOLDS"
    assert "min_required_insertion_depth_m" in res["owner_approval_pending"]
    assert "approved_min_stable_insertion_frames" in res["owner_approval_pending"]
    assert "max_allowed_contact_force_n" in res["owner_approval_pending"]
    assert "approved_sustained_force_min_duration_s" in res["owner_approval_pending"]
    assert "max_allowed_peak_contact_force_n" in res["owner_approval_pending"]
    assert "max_allowed_force_impulse_ns" in res["owner_approval_pending"]
    assert "max_allowed_altitude_error_m" in res["owner_approval_pending"]
    for gname in (
        "insertion_depth_gate",
        "contact_force_peak_gate",
        "contact_force_sustained_gate",
        "contact_force_impulse_gate",
        "altitude_error_gate",
    ):
        g = next(x for x in res["gates"] if x["gate_name"] == gname)
        assert g["status"] == "REQUIRES_OWNER_APPROVAL"
        assert g["owner_approval_pending"] is True


def test_13_require_telemetry_gates_cannot_pass_when_skipped() -> None:
    res = evaluate_full_episode_qualification(
        _base_report(None),
        _approved_spec(),
        require_telemetry_gates=True,
    )
    assert res["verdict"] == "BLOCKED_MISSING_TELEMETRY"
    assert res["hard_gates_passed"] is False


def test_14_single_spike_not_sustained_and_15_missing_not_zero() -> None:
    frames = _valid_frames(5)
    frames[0]["contact_force_n"] = [0.0, 0.0, 40.0]  # 0.01 s < 0.02 s sustained min
    res = evaluate_full_episode_qualification(_base_report(frames), _approved_spec())
    assert res["verdict"] == "QUALIFIED"
    sus_gate = next(g for g in res["gates"] if g["gate_name"] == "contact_force_sustained_gate")
    assert sus_gate["status"] == "PASS"

    # Missing force is NEVER silently replaced with zero.
    frames_miss = _valid_frames(5)
    del frames_miss[3]["contact_force_n"]
    res_miss = evaluate_full_episode_qualification(_base_report(frames_miss), _approved_spec())
    assert res_miss["verdict"] == "BLOCKED_MISSING_TELEMETRY"
