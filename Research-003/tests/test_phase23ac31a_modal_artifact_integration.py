"""Phase 2.3AC.31A — Offline tests for Modal diagnostic artifact RPC transport & preflight."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from probe1_world_model.phase23ac29_diagnostic_artifact import (
    classify_seven_thresholds,
    encode_diagnostic_artifact_bundle,
    evaluate_ac31a_diagnostic_preflight,
    receive_and_verify_diagnostic_artifact,
)


def _sample_500hz_payload(n_ctrl: int = 20) -> Dict[str, Any]:
    frames = []
    for i in range(n_ctrl):
        frames.append(
            {
                "control_step_idx": i,
                "timestamp_ns": (i + 1) * 10_000_000,
                "q_rad": [0.0, -0.3, 0.0, -2.0, 0.0, 1.7, 0.7],
                "dq_rad_s": [0.0] * 7,
                "q_target_rad": [0.0, -0.3, 0.0, -2.0, 0.0, 1.7, 0.7],
                "substep_contact_forces": [
                    {
                        "substep_idx": s,
                        "timestamp_ns": i * 10_000_000 + (s + 1) * 2_000_000,
                        "per_filter_vectors_n": [[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                        "per_filter_norms_n": [0.5, 0.0, 0.0, 0.0],
                    }
                    for s in range(5)
                ],
            }
        )
    return {
        "schema_version": "probe1_p23p_single_episode_v1.1",
        "episode_id": "p16_nominal_approach_v2_00",
        "telemetry_frames": frames,
    }


def test_modal_rpc_bundle_roundtrip_independent_of_stdout(tmp_path: Path) -> None:
    payload = _sample_500hz_payload(25)
    bundle = encode_diagnostic_artifact_bundle(
        payload,
        allow_diagnostic_artifact_return=True,
        expected_episode_id="p16_nominal_approach_v2_00",
        expected_control_steps=25,
    )
    assert bundle["PAYLOAD_GENERATED"] is True
    assert bundle["transport"] == "modal_rpc_zlib_b64_v1"
    assert bundle["compressed_size_bytes"] < bundle["raw_size_bytes"]

    out_path = tmp_path / "diagnostics" / "ac31a_diag.json"
    res = receive_and_verify_diagnostic_artifact(
        bundle,
        out_path,
        allow_diagnostic_artifact_return=True,
        expected_episode_id="p16_nominal_approach_v2_00",
        expected_control_steps=25,
    )
    assert res["PAYLOAD_GENERATED"] is True
    assert res["ARTIFACT_RETURNED"] is True
    assert res["ARTIFACT_INTEGRITY_VERIFIED"] is True
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(loaded["telemetry_frames"]) == 25
    assert len(loaded["telemetry_frames"][0]["substep_contact_forces"]) == 5


def test_corrupt_and_missing_bundles_rejected(tmp_path: Path) -> None:
    out_path = tmp_path / "diagnostics" / "bad.json"
    missing = receive_and_verify_diagnostic_artifact(None, out_path, allow_diagnostic_artifact_return=True)
    assert missing["ARTIFACT_RETURNED"] is False
    assert missing["ARTIFACT_INTEGRITY_VERIFIED"] is False

    bundle = encode_diagnostic_artifact_bundle(_sample_500hz_payload(3), allow_diagnostic_artifact_return=True)
    tampered = dict(bundle, compressed_sha256="0" * 64)
    bad_comp = receive_and_verify_diagnostic_artifact(tampered, out_path, allow_diagnostic_artifact_return=True)
    assert bad_comp["ARTIFACT_RETURNED"] is True
    assert bad_comp["ARTIFACT_INTEGRITY_VERIFIED"] is False

    bad_payload = dict(bundle, payload_sha256="f" * 64)
    bad_sha = receive_and_verify_diagnostic_artifact(bad_payload, out_path, allow_diagnostic_artifact_return=True)
    assert bad_sha["ARTIFACT_INTEGRITY_VERIFIED"] is False


def test_encode_and_receive_enforce_auth_and_dataset_isolation(tmp_path: Path) -> None:
    payload = _sample_500hz_payload(2)
    with pytest.raises(PermissionError):
        encode_diagnostic_artifact_bundle(payload, allow_diagnostic_artifact_return=False)
    with pytest.raises(PermissionError):
        encode_diagnostic_artifact_bundle(payload, allow_diagnostic_artifact_return=True, training_permitted=1)
    with pytest.raises(PermissionError):
        encode_diagnostic_artifact_bundle(payload, allow_diagnostic_artifact_return=True, persistence_enabled=1)

    bundle = encode_diagnostic_artifact_bundle(payload, allow_diagnostic_artifact_return=True)
    with pytest.raises(PermissionError):
        receive_and_verify_diagnostic_artifact(
            bundle,
            tmp_path / "datasets" / "forbidden.json",
            allow_diagnostic_artifact_return=True,
        )


def test_preflight_separates_diagnostic_from_dataset_qualification() -> None:
    cfg = {"max_control_steps": 260, "expected_physics_substeps": 1300}
    sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    res = evaluate_ac31a_diagnostic_preflight(
        expected_config_sha256=sha,
        actual_config=cfg,
        owner_authorized=True,
        execution_authorized=1,
        authorization_expired=False,
        allow_diagnostic_artifact_return=True,
        eula_accepted=True,
        pinned_image_id="im-wL9XuJayzChwRHFFcTmd43",
        qualification_thresholds_approved=False,
        runtime_abort_limits_confirmed=True,
    )
    assert res["DIAGNOSTIC_EXECUTION_ELIGIBLE"] is True
    assert res["DATASET_QUALIFICATION_ELIGIBLE"] is False
    assert len(res["threshold_classification"]) == 7

    # Expired auth or mismatched hash blocks diagnostic eligibility.
    bad_exp = evaluate_ac31a_diagnostic_preflight(
        expected_config_sha256=sha,
        actual_config=cfg,
        owner_authorized=True,
        execution_authorized=1,
        authorization_expired=True,
        allow_diagnostic_artifact_return=True,
        eula_accepted=True,
        pinned_image_id="im-wL9XuJayzChwRHFFcTmd43",
        runtime_abort_limits_confirmed=True,
    )
    assert bad_exp["DIAGNOSTIC_EXECUTION_ELIGIBLE"] is False

    bad_sha = evaluate_ac31a_diagnostic_preflight(
        expected_config_sha256="0" * 64,
        actual_config=cfg,
        owner_authorized=True,
        execution_authorized=1,
        allow_diagnostic_artifact_return=True,
        eula_accepted=True,
        pinned_image_id="im-wL9XuJayzChwRHFFcTmd43",
        runtime_abort_limits_confirmed=True,
    )
    assert bad_sha["DIAGNOSTIC_EXECUTION_ELIGIBLE"] is False


def test_seven_thresholds_classified() -> None:
    cls = classify_seven_thresholds()
    assert len(cls) == 7
    by_name = {c["field"]: c["classification"] for c in cls}
    assert by_name["max_allowed_force_impulse_ns"] == "QUALIFICATION_ONLY"
    assert by_name["max_allowed_contact_force_n"] == "DUAL_PURPOSE"
    assert by_name["max_allowed_altitude_error_m"] == "DUAL_PURPOSE"
