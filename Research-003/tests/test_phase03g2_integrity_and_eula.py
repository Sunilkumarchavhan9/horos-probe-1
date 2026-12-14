"""Phase 0.3G.2 regression tests for detached artifact integrity, EULA records, and Modal persistence.

All Modal and simulator dependencies are mocked; these are CPU safety tests only,
NOT live hardware qualification.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Dict

import pytest

from probe1_3d.modal_sim_infra import (
    HumanApprovalGate,
    NvidiaEulaAcceptanceRecord,
    apply_nvidia_eula_env_after_validation,
)
from probe1_3d.phase03g_qualification import (
    MANIFEST_SCHEMA_VERSION,
    persist_and_verify_modal_artifacts,
    verify_report_against_detached_manifest,
    write_detached_sha256_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_detached_manifest_generation_verification_and_tamper_detection(tmp_path: Path) -> None:
    report_path = tmp_path / "phase03g_qualification_report.json"
    manifest_path = tmp_path / "phase03g_qualification_report.manifest.json"

    report_path.write_text('{"overall_status": "PASS", "checks": {}}', encoding="utf-8")
    manifest = write_detached_sha256_manifest(report_path, manifest_path)
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["artifact_filename"] == "phase03g_qualification_report.json"
    assert len(manifest["sha256"]) == 64
    assert manifest["size_bytes"] == report_path.stat().st_size

    # Valid report + detached manifest -> PASS
    ok_res = verify_report_against_detached_manifest(report_path, manifest_path)
    assert ok_res.status == "PASS"

    # Tamper report after manifest creation -> FAIL
    report_path.write_text('{"overall_status": "PASS", "checks": {"tampered": true}}', encoding="utf-8")
    tamper_res = verify_report_against_detached_manifest(report_path, manifest_path)
    assert tamper_res.status == "FAIL"
    assert "do not match" in (tamper_res.failure_reason or "")

    # Missing manifest -> FAIL
    manifest_path.unlink()
    missing_manifest = verify_report_against_detached_manifest(report_path, manifest_path)
    assert missing_manifest.status == "FAIL"

    # Missing report -> FAIL
    report_path.unlink()
    missing_report = verify_report_against_detached_manifest(report_path, manifest_path)
    assert missing_report.status == "FAIL"


def test_nvidia_eula_acceptance_record_validation_and_env_guard() -> None:
    env: Dict[str, str] = {}

    # Missing EULA record -> blocked, env vars NOT set
    gate_missing = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=True,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver_identity="Sunil Kumar Chavhan",
        eula_record=None,
    )
    with pytest.raises(PermissionError, match="NvidiaEulaAcceptanceRecord"):
        apply_nvidia_eula_env_after_validation(gate_missing, environ=env)
    assert "ACCEPT_EULA" not in env
    assert "OMNI_KIT_ACCEPT_EULA" not in env

    # Incomplete EULA record (missing timestamp) -> blocked
    gate_no_ts = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approver_identity="Sunil Kumar Chavhan",
        eula_record=NvidiaEulaAcceptanceRecord(
            accepted=True,
            approver_identity="Sunil Kumar Chavhan",
            accepted_at_utc=None,
        ),
    )
    with pytest.raises(PermissionError, match="accepted_at_utc"):
        apply_nvidia_eula_env_after_validation(gate_no_ts, environ=env)
    assert "ACCEPT_EULA" not in env

    # Mismatched approver -> blocked
    gate_mismatch = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approver_identity="Sunil Kumar Chavhan",
        eula_record=NvidiaEulaAcceptanceRecord(
            accepted=True,
            approver_identity="Someone Else",
            accepted_at_utc="2026-12-14T22:25:00Z",
        ),
    )
    with pytest.raises(PermissionError, match="does not match"):
        apply_nvidia_eula_env_after_validation(gate_mismatch, environ=env)

    # Valid EULA record -> passes and sets env vars ONLY after validation
    gate_ok = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=True,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver_identity="Sunil Kumar Chavhan",
        eula_record=NvidiaEulaAcceptanceRecord(
            accepted=True,
            approver_identity="Sunil Kumar Chavhan",
            accepted_at_utc="2026-12-14T22:25:00Z",
            eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
            acceptance_source="cli_explicit_flag",
        ),
    )
    rec = apply_nvidia_eula_env_after_validation(gate_ok, environ=env)
    assert rec.accepted is True
    assert env["ACCEPT_EULA"] == "Y"
    assert env["OMNI_KIT_ACCEPT_EULA"] == "YES"


def test_modal_persistence_commit_failure_and_post_commit_verification(tmp_path: Path) -> None:
    report_path = tmp_path / "phase03g_qualification_report.json"
    manifest_path = tmp_path / "phase03g_qualification_report.manifest.json"
    report_path.write_text('{"overall_status": "PASS"}', encoding="utf-8")
    write_detached_sha256_manifest(report_path, manifest_path)

    # 1. Commit exception -> FAIL
    def _fail_commit() -> None:
        raise RuntimeError("Modal volume commit network error")

    res_commit_fail = persist_and_verify_modal_artifacts(
        output_dir=tmp_path,
        report_filename="phase03g_qualification_report.json",
        manifest_filename="phase03g_qualification_report.manifest.json",
        commit_fn=_fail_commit,
    )
    assert res_commit_fail["persisted"] is False
    assert res_commit_fail["verification_status"] == "FAIL"
    assert "commit failed" in res_commit_fail["reason"]

    # 2. Post-commit corruption -> FAIL
    def _corrupt_during_commit() -> None:
        report_path.write_text('{"overall_status": "CORRUPTED"}', encoding="utf-8")

    res_post_fail = persist_and_verify_modal_artifacts(
        output_dir=tmp_path,
        report_filename="phase03g_qualification_report.json",
        manifest_filename="phase03g_qualification_report.manifest.json",
        commit_fn=_corrupt_during_commit,
    )
    assert res_post_fail["persisted"] is False
    assert res_post_fail["verification_status"] == "FAIL"
    assert "Post-commit verification failed" in res_post_fail["reason"]

    # 3. Clean commit + valid detached manifest -> PASS
    write_detached_sha256_manifest(report_path, manifest_path)
    res_ok = persist_and_verify_modal_artifacts(
        output_dir=tmp_path,
        report_filename="phase03g_qualification_report.json",
        manifest_filename="phase03g_qualification_report.manifest.json",
        commit_fn=lambda: None,
    )
    assert res_ok["persisted"] is True
    assert res_ok["verification_status"] == "PASS"
    assert len(res_ok["sha256"]) == 64


def test_modal_cli_blocks_phase03g_execute_without_eula_timestamp(
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = REPO_ROOT / "Research-003" / "scripts" / "modal_sim_app.py"
    spec = importlib.util.spec_from_file_location("modal_sim_app_03g2", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rc = mod.main(
        [
            "--job-id",
            "no-ts",
            "--job-kind",
            "phase03g_qualification",
            "--execute",
            "--accept-nvidia-eula",
            "--approve-remote-image-build",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "Sunil Kumar Chavhan",
        ]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "BLOCKED"
