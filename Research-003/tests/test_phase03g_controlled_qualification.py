"""Phase 0.3G tests for 11-point runtime evidence, budget/timeout limits, and artifact integrity."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from probe1_3d.modal_sim_infra import (
    HumanApprovalGate,
    ModalJobConfig,
    plan_or_validate_modal_job,
)
from probe1_3d.phase03g_qualification import (
    ELEVEN_CHECK_NAMES,
    compute_artifact_sha256,
    evaluate_eleven_point_runtime_evidence,
    verify_persisted_artifact_integrity,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_eleven_point_runtime_evidence_missing_and_failures(tmp_path: Path) -> None:
    # Missing all runtime observations -> NOT_VERIFIED
    missing = evaluate_eleven_point_runtime_evidence(
        gpu_name=None,
        driver_version=None,
        cuda_available=None,
        vulkan_initialized=None,
        rtx_rendering_verified=None,
        isaacsim_version=None,
        isaaclab_version=None,
        franka_initialized=None,
        physics_stepped=None,
        gravity_drop_m=None,
        contact_force_finite=None,
        rgbd_frames_valid=None,
    )
    assert set(missing.keys()) == set(ELEVEN_CHECK_NAMES)
    assert all(c.status == "NOT_VERIFIED" for c in missing.values())

    # Invalid GPU, Vulkan/RTX failure, Isaac Sim version mismatch, zero gravity drop, bad RGB-D -> FAIL
    failed = evaluate_eleven_point_runtime_evidence(
        gpu_name="NVIDIA A100-SXM4-80GB",
        driver_version="580.65.06",
        cuda_available=True,
        vulkan_initialized=False,
        rtx_rendering_verified=False,
        isaacsim_version="5.0.0",
        isaaclab_version="2.2.0",
        franka_initialized=False,
        physics_stepped=False,
        gravity_drop_m=0.0,
        contact_force_finite=False,
        rgbd_frames_valid=False,
    )
    assert failed["01_modal_gpu_allocation_and_identity"].status == "FAIL"
    assert failed["03_vulkan_device_enumeration"].status == "FAIL"
    assert failed["04_rtx_rendering_capability"].status == "FAIL"
    assert failed["05_isaac_sim_startup"].status == "FAIL"
    assert failed["06_isaac_lab_compatibility"].status == "FAIL"
    assert failed["09_gravity_and_contact_measurable"].status == "FAIL"
    assert failed["10_camera_rgbd_frames"].status == "FAIL"

    # Complete valid evidence + verified artifact -> all 11 PASS
    art = tmp_path / "phase03f_qualification_report.json"
    art.write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
    sha = compute_artifact_sha256(art)
    art_check = verify_persisted_artifact_integrity(art, expected_sha256=sha)
    assert art_check.status == "PASS"

    passed = evaluate_eleven_point_runtime_evidence(
        gpu_name="NVIDIA L40S",
        driver_version="580.65.06",
        cuda_available=True,
        vulkan_initialized=True,
        rtx_rendering_verified=True,
        isaacsim_version="5.1.0",
        isaaclab_version="2.3.2",
        franka_initialized=True,
        physics_stepped=True,
        gravity_drop_m=0.049,
        contact_force_finite=True,
        rgbd_frames_valid=True,
        artifact_check=art_check,
    )
    assert all(c.status == "PASS" for c in passed.values())


def test_artifact_integrity_rejects_missing_empty_and_tampered(tmp_path: Path) -> None:
    assert verify_persisted_artifact_integrity(tmp_path / "missing.json").status == "FAIL"

    empty = tmp_path / "empty.json"
    empty.write_bytes(b"")
    assert verify_persisted_artifact_integrity(empty).status == "FAIL"

    valid = tmp_path / "report.json"
    valid.write_text('{"ok": true}', encoding="utf-8")
    assert verify_persisted_artifact_integrity(valid, expected_sha256="0" * 64).status == "FAIL"


def test_timeout_and_spend_limit_enforcement_and_approval_gates(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValueError, match="max_duration_seconds"):
        ModalJobConfig(job_id="bad-dur", job_kind="phase03f_qualification", max_duration_seconds=0)
    with pytest.raises(ValueError, match="max_duration_seconds"):
        ModalJobConfig(job_id="too-long", job_kind="phase03f_qualification", max_duration_seconds=7200)
    with pytest.raises(ValueError, match="exceeds configured max_spend_usd"):
        ModalJobConfig(
            job_id="over-budget",
            job_kind="phase03f_qualification",
            max_duration_seconds=900,
            max_spend_usd=0.10,
        )

    # Valid budget in dry-run still keeps all approvals False and gpu_provisioned=False
    ok_job = ModalJobConfig(
        job_id="within-budget",
        job_kind="phase03f_qualification",
        max_duration_seconds=900,
        max_spend_usd=1.00,
    )
    plan = plan_or_validate_modal_job(ok_job)
    assert plan["status"] == "DRY_RUN_ONLY"
    assert plan["gpu_provisioned"] is False

    app_path = REPO_ROOT / "Research-003" / "scripts" / "modal_sim_app.py"
    spec = importlib.util.spec_from_file_location("modal_sim_app_p03g", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rc_over = mod.main(
        [
            "--job-id",
            "cli-over-budget",
            "--job-kind",
            "phase03f_qualification",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "0.10",
        ]
    )
    assert rc_over == 1
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"

    # Approval gates remain enforced when budget is valid
    gate = HumanApprovalGate()
    with pytest.raises(PermissionError):
        gate.require_all_live_approvals()
