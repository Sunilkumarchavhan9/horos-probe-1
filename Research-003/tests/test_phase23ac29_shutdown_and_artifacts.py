"""Phase 2.3AC.29 — Regression tests for shutdown classification & diagnostic artifact retention."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from probe1_world_model.phase23ac8_qualification_spec import (
    FullEpisodeQualificationSpec,
    evaluate_full_episode_qualification,
)
from probe1_world_model.phase23ac29_diagnostic_artifact import (
    retain_diagnostic_artifact,
    verify_diagnostic_payload_integrity,
)


def _base_report(*, shutdown_mode: str, steps: int = 400, substeps: int = 2000, obs: int = 80) -> Dict[str, Any]:
    return {
        "controller_version": "probe1_controller_v2_1",
        "controller_implementation_sha256": "e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75",
        "training_occurred": False,
        "completed_control_steps": steps,
        "physics_substeps_executed": substeps,
        "observation_frame_count": obs,
        "scene_integrity_pre": {"SCENE_INTEGRITY_VERIFIED": True},
        "scene_integrity_post": {"SCENE_INTEGRITY_VERIFIED": True},
        "abort_frame_snapshot": None,
        "shutdown_mode": shutdown_mode,
        "diagnostic_mode": False,
    }


def _gate(res: Dict[str, Any], name: str) -> Dict[str, Any]:
    for g in res["safety_gate_assessment"]["gates"]:
        if g["gate_name"] == name:
            return g
    raise KeyError(name)


def _sample_payload(n_steps: int = 3) -> Dict[str, Any]:
    return {
        "schema_version": "probe1_p23p_single_episode_v1.1",
        "episode_id": "p16_nominal_approach_v2_00",
        "telemetry_frames": [
            {
                "control_step_idx": i,
                "timestamp_ns": (i + 1) * 10_000_000,
                "q_rad": [0.0] * 7,
                "dq_rad_s": [0.0] * 7,
                "q_target_rad": [0.0] * 7,
            }
            for i in range(n_steps)
        ],
    }


def test_shutdown_graceful_is_honest_and_complete() -> None:
    spec = FullEpisodeQualificationSpec(
        controller_version="probe1_controller_v2_1",
        controller_implementation_sha256="e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75",
    )
    res = evaluate_full_episode_qualification(_base_report(shutdown_mode="GRACEFUL"), spec)
    assert _gate(res, "shutdown_honestly_classified")["status"] == "PASS"
    assert res["data_integrity"]["shutdown_lifecycle_complete"] is True
    assert res["data_integrity"]["shutdown_mode"] == "GRACEFUL"


def test_shutdown_incomplete_is_honestly_classified_but_never_complete() -> None:
    spec = FullEpisodeQualificationSpec(
        controller_version="probe1_controller_v2_1",
        controller_implementation_sha256="e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75",
    )
    res = evaluate_full_episode_qualification(_base_report(shutdown_mode="SHUTDOWN_INCOMPLETE"), spec)
    assert _gate(res, "shutdown_honestly_classified")["status"] == "PASS"
    assert res["data_integrity"]["telemetry_complete"] is True
    assert res["data_integrity"]["shutdown_lifecycle_complete"] is False
    assert res["data_integrity"]["shutdown_mode"] == "SHUTDOWN_INCOMPLETE"


def test_telemetry_incomplete_and_shutdown_incomplete_both_flagged() -> None:
    spec = FullEpisodeQualificationSpec(
        controller_version="probe1_controller_v2_1",
        controller_implementation_sha256="e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75",
    )
    res = evaluate_full_episode_qualification(
        _base_report(shutdown_mode="SHUTDOWN_INCOMPLETE", steps=200, substeps=1000, obs=40),
        spec,
    )
    assert _gate(res, "shutdown_honestly_classified")["status"] == "PASS"
    assert res["data_integrity"]["telemetry_complete"] is False
    assert res["data_integrity"]["shutdown_lifecycle_complete"] is False


def test_unknown_shutdown_mode_fails_closed() -> None:
    spec = FullEpisodeQualificationSpec(
        controller_version="probe1_controller_v2_1",
        controller_implementation_sha256="e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75",
    )
    res = evaluate_full_episode_qualification(_base_report(shutdown_mode="UNKNOWN_STATE"), spec)
    assert _gate(res, "shutdown_honestly_classified")["status"] == "FAIL"
    assert res["data_integrity"]["shutdown_lifecycle_complete"] is False


def test_retain_diagnostic_artifact_roundtrip_and_distinct_outcomes(tmp_path: Path) -> None:
    out_file = tmp_path / "diagnostics" / "diag_01.json"
    res = retain_diagnostic_artifact(
        _sample_payload(3),
        out_file,
        allow_diagnostic_artifact_return=True,
        expected_episode_id="p16_nominal_approach_v2_00",
        expected_control_steps=3,
    )
    assert res["PAYLOAD_GENERATED"] is True
    assert res["ARTIFACT_RETURNED"] is True
    assert res["ARTIFACT_INTEGRITY_VERIFIED"] is True
    assert res["size_bytes"] > 0
    assert len(res["payload_sha256"]) == 64


def test_retain_diagnostic_artifact_enforces_authorization_and_dataset_isolation(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        retain_diagnostic_artifact(_sample_payload(), tmp_path / "a.json", allow_diagnostic_artifact_return=False)
    with pytest.raises(PermissionError):
        retain_diagnostic_artifact(_sample_payload(), tmp_path / "a.json", allow_diagnostic_artifact_return=True, training_permitted=1)
    with pytest.raises(PermissionError):
        retain_diagnostic_artifact(_sample_payload(), tmp_path / "a.json", allow_diagnostic_artifact_return=True, persistence_enabled=1)
    with pytest.raises(PermissionError):
        retain_diagnostic_artifact(_sample_payload(), tmp_path / "datasets" / "bad.json", allow_diagnostic_artifact_return=True)


def test_verify_diagnostic_payload_catches_nan_dup_order_schema_and_sha() -> None:
    bad_nan = _sample_payload()
    bad_nan["telemetry_frames"][0]["q_rad"][0] = float("nan")
    assert verify_diagnostic_payload_integrity(bad_nan)["ARTIFACT_INTEGRITY_VERIFIED"] is False

    bad_dup = _sample_payload(2)
    bad_dup["telemetry_frames"][1]["control_step_idx"] = 0
    assert verify_diagnostic_payload_integrity(bad_dup)["ARTIFACT_INTEGRITY_VERIFIED"] is False

    bad_ts = _sample_payload(2)
    bad_ts["telemetry_frames"][1]["timestamp_ns"] = bad_ts["telemetry_frames"][0]["timestamp_ns"]
    assert verify_diagnostic_payload_integrity(bad_ts)["ARTIFACT_INTEGRITY_VERIFIED"] is False

    bad_schema = _sample_payload()
    bad_schema["schema_version"] = "invalid"
    assert verify_diagnostic_payload_integrity(bad_schema)["ARTIFACT_INTEGRITY_VERIFIED"] is False

    bad_sha = verify_diagnostic_payload_integrity(_sample_payload(), expected_sha256="0" * 64)
    assert bad_sha["ARTIFACT_INTEGRITY_VERIFIED"] is False
