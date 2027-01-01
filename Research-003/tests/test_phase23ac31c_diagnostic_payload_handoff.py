"""Phase 2.3AC.31C — End-to-end offline tests for ephemeral diagnostic payload handoff."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from probe1_world_model.phase21_episode_collector import (
    CONTROLLER_VERSION_V2_1,
    IsaacLabFrankaBackend,
)
from probe1_world_model.phase23ac29_diagnostic_artifact import (
    load_and_encode_ephemeral_diagnostic_payload,
    receive_and_verify_diagnostic_artifact,
    validate_ephemeral_payload_path,
)
from probe1_world_model.phase23p_single_episode_collector import (
    ARM_B_MANIFEST_SHA256,
    DEFAULT_ARM_B_MANIFEST_PATH,
    run_single_diagnostic_episode,
)
from test_phase23ac12_real_telemetry_integration import _make_mock_runtime


def test_collector_handoff_to_rpc_bundle_without_stdout_frames(tmp_path: Path) -> None:
    tmp_payload = tmp_path / "ephemeral_diag.json"
    out_artifact = tmp_path / "received_diag.json"
    rt = _make_mock_runtime()
    backend = IsaacLabFrankaBackend(
        headless=True,
        enable_cameras=False,
        controller_version=CONTROLLER_VERSION_V2_1,
        runtime_hooks={"create_runtime": rt["create_runtime"]},
    )
    res = run_single_diagnostic_episode(
        episode_id="p16_nominal_approach_v2_00",
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=False,
        controller_version=CONTROLLER_VERSION_V2_1,
        arm_b_manifest_path=DEFAULT_ARM_B_MANIFEST_PATH,
        expected_arm_b_manifest_sha256=ARM_B_MANIFEST_SHA256,
        diagnostic_mode=True,
        max_control_steps=5,
        diagnostic_payload_out=tmp_payload,
        backend=backend,
    )
    # Stdout summary result MUST NOT carry raw telemetry_frames.
    assert "telemetry_frames" not in res
    assert res["persisted"] is False
    assert res["training_occurred"] is False
    assert res["diagnostic_payload_handoff"]["ARTIFACT_INTEGRITY_VERIFIED"] is True
    assert tmp_payload.is_file()

    # Modal wrapper reads ephemeral file, encodes bundle, and ALWAYS cleans up tmp file.
    bundle = load_and_encode_ephemeral_diagnostic_payload(
        tmp_payload,
        allow_diagnostic_artifact_return=True,
        expected_episode_id="p16_nominal_approach_v2_00",
        expected_control_steps=5,
    )
    assert not tmp_payload.exists()
    assert bundle["PAYLOAD_GENERATED"] is True

    # Local receiver independently verifies SHA-256 and retains diagnostic artifact.
    received = receive_and_verify_diagnostic_artifact(
        bundle,
        out_artifact,
        allow_diagnostic_artifact_return=True,
        expected_episode_id="p16_nominal_approach_v2_00",
        expected_control_steps=5,
    )
    assert received["PAYLOAD_GENERATED"] is True
    assert received["ARTIFACT_RETURNED"] is True
    assert received["ARTIFACT_INTEGRITY_VERIFIED"] is True

    loaded = json.loads(out_artifact.read_text(encoding="utf-8"))
    assert len(loaded["telemetry_frames"]) == 5
    assert len(loaded["telemetry_frames"][0]["substep_contact_forces"]) == 5


def test_missing_corrupt_and_empty_ephemeral_payload_fail_closed_and_cleanup(tmp_path: Path) -> None:
    missing = load_and_encode_ephemeral_diagnostic_payload(tmp_path / "does_not_exist.json")
    assert missing["PAYLOAD_GENERATED"] is False
    assert missing["ARTIFACT_INTEGRITY_VERIFIED"] is False

    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{not-json", encoding="utf-8")
    corrupt = load_and_encode_ephemeral_diagnostic_payload(corrupt_file)
    assert corrupt["PAYLOAD_GENERATED"] is False
    assert not corrupt_file.exists()

    empty_file = tmp_path / "empty_frames.json"
    empty_file.write_text(
        json.dumps({"schema_version": "probe1_p23p_single_episode_v1.1", "episode_id": "ep", "telemetry_frames": []}),
        encoding="utf-8",
    )
    empty = load_and_encode_ephemeral_diagnostic_payload(empty_file)
    assert empty["PAYLOAD_GENERATED"] is False
    assert not empty_file.exists()


def test_ephemeral_path_rejects_datasets_vol_and_traversal(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        validate_ephemeral_payload_path(tmp_path / "datasets" / "bad.json")
    with pytest.raises(PermissionError):
        validate_ephemeral_payload_path(Path("/vol/sim_outputs/bad.json"))
    with pytest.raises(PermissionError):
        validate_ephemeral_payload_path(tmp_path / ".." / "escape.json")
