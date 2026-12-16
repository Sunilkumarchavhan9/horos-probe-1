"""Regression tests for Phase 0.4.9 pre-execution safety audit defect closures."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_phase03g_qualification as qual_runner  # noqa: E402
from probe1_3d.phase03g_qualification import (  # noqa: E402
    evaluate_eleven_point_runtime_evidence,
    write_detached_sha256_manifest,
)
from probe1_3d.phase048_r580_validation import (  # noqa: E402
    PHYSICS_ONLY_REQUIRED_PASS_CHECKS,
    is_r580_driver_compliant,
    should_proceed_to_operation_a,
)
from probe1_3d.runtime_preflight import _parse_ver_tuple  # noqa: E402


def test_malformed_driver_version_strings_fail_closed() -> None:
    assert _parse_ver_tuple("580.65.06abc") is None
    assert is_r580_driver_compliant("580.65.06abc") is False
    assert is_r580_driver_compliant("580.65") is False
    assert is_r580_driver_compliant("") is False


def test_gpu_identity_check_supports_non_modal_provider_and_l4() -> None:
    checks = evaluate_eleven_point_runtime_evidence(
        gpu_name="NVIDIA L4",
        driver_version="580.65.06",
        cuda_available=True,
        vulkan_initialized=True,
        rtx_rendering_verified=True,
        isaacsim_version="5.1.0",
        isaaclab_version="2.3.2",
        franka_initialized=True,
        physics_stepped=True,
        gravity_drop_m=0.05,
        contact_force_finite=True,
        rgbd_frames_valid=True,
        evidence_location="brev_report.json",
        provider="nvidia_brev",
    )
    gpu_check = checks["01_modal_gpu_allocation_and_identity"]
    assert gpu_check.status == "PASS"
    assert "Modal" not in gpu_check.expected_behavior


def test_stage_gate_verifies_detached_manifest_and_blocks_tampered(tmp_path: Path) -> None:
    checks = {name: {"status": "PASS"} for name in PHYSICS_ONLY_REQUIRED_PASS_CHECKS}
    rep = tmp_path / "phys.json"
    man = tmp_path / "phys.manifest.json"
    rep.write_text(json.dumps({"overall_status": "NOT_VERIFIED", "checks": checks}), encoding="utf-8")
    write_detached_sha256_manifest(rep, man)

    ok, _ = should_proceed_to_operation_a(
        json.loads(rep.read_text(encoding="utf-8")),
        full_qual_authorized=True,
        report_path=rep,
        manifest_path=man,
    )
    assert ok is True

    rep.write_text(json.dumps({"overall_status": "NOT_VERIFIED", "checks": checks, "tampered": True}), encoding="utf-8")
    ok_bad, reason_bad = should_proceed_to_operation_a(
        json.loads(rep.read_text(encoding="utf-8")),
        full_qual_authorized=True,
        report_path=rep,
        manifest_path=man,
    )
    assert ok_bad is False
    assert "manifest" in reason_bad.lower()


def test_runner_cli_enforces_physics_only_report_gate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        qual_runner,
        "evaluate_runtime_compatibility",
        lambda **_kw: {"status": "READY_FOR_SMOKE_TEST", "compatible": True, "blocking_reasons": []},
    )
    called = {"live": False}
    monkeypatch.setattr(qual_runner, "_collect_live_observations", lambda *a, **kw: called.update({"live": True}) or {})

    phys_rep = tmp_path / "phys.json"
    phys_man = tmp_path / "phys.manifest.json"
    phys_rep.write_text(json.dumps({"overall_status": "FAIL", "checks": {}}), encoding="utf-8")
    write_detached_sha256_manifest(phys_rep, phys_man)

    out_dir = tmp_path / "op_a"
    out_dir.mkdir()
    rc = qual_runner.main(
        [
            "--output-dir",
            str(out_dir),
            "--execute",
            "--accept-nvidia-eula",
            "--approve-remote-image-build",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "Test Reviewer",
            "--eula-accepted-at",
            "2026-12-16T00:00:00Z",
            "--physics-only-report",
            str(phys_rep),
            "--approve-operation-a",
        ]
    )
    assert rc == 1
    assert called["live"] is False
    op_a_rep = json.loads((out_dir / "phase03g_qualification_report.json").read_text(encoding="utf-8"))
    assert op_a_rep["overall_status"] == "BLOCKED_BY_APPROVAL"
    assert "STOPPED" in op_a_rep["reason"]
