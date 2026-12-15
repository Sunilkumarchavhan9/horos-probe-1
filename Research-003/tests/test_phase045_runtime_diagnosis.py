"""Phase 0.4.5 offline diagnostic matrix, crash signature, and physics-only audit tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_3D = REPO_ROOT / "Research-003" / "src"
SCRIPTS_3D = REPO_ROOT / "Research-003" / "scripts"
for p in (str(SRC_3D), str(SCRIPTS_3D)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_phase03g_qualification as qual_runner  # noqa: E402
from probe1_3d.phase045_runtime_diagnosis import (  # noqa: E402
    ELEVEN_STAGE_DIAGNOSTIC_MATRIX,
    audit_physics_only_report,
    classify_crash_signature,
    export_diagnostic_matrix_summary,
)


def test_eleven_stage_diagnostic_matrix_completeness():
    assert len(ELEVEN_STAGE_DIAGNOSTIC_MATRIX) == 11
    ids = [s.stage_id for s in ELEVEN_STAGE_DIAGNOSTIC_MATRIX]
    assert ids == list(range(1, 12))
    assert ELEVEN_STAGE_DIAGNOSTIC_MATRIX[0].can_run_without_gpu is True
    assert ELEVEN_STAGE_DIAGNOSTIC_MATRIX[0].requires_approved_gpu is False
    assert all(s.requires_approved_gpu for s in ELEVEN_STAGE_DIAGNOSTIC_MATRIX[1:])
    summary = export_diagnostic_matrix_summary()
    assert len(summary) == 11
    assert summary[6]["name"] == "RTX Hydra engine initialization"


def test_classify_crash_signature_detects_qual02_and_qual03_failures():
    qual02_log = (
        "[Error] [carb.graphics-vulkan.plugin] VkResult: ERROR_INCOMPATIBLE_DRIVER\n"
        "Error: libXt.so.6: cannot open shared object file\n"
        "[Error] [omni.physx.plugin] CUDA libs are present, but no suitable CUDA GPU was found!\n"
    )
    c2 = classify_crash_signature(qual02_log)
    assert c2["has_vulkan_error"] is True
    assert c2["has_missing_libxt"] is True
    assert "physx_no_cuda_gpu" in c2["matched_signatures"]

    qual03_log = (
        "[Warning] [rtx.neuraylib.plugin] It appears that the \"nvidia\" kernel module is not loaded.\n"
        "003: librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de\n"
        "014: libomni.usd.so!omni::usd::UsdManager::createHydraEngine\n"
    )
    c3 = classify_crash_signature(qual03_log)
    assert c3["has_rtx_hydra_crash"] is True
    assert "missing_nvidia_kernel_module_warning" in c3["matched_signatures"]


def test_physics_only_audit_rejects_false_pass_and_accepts_not_verified(tmp_path: Path, monkeypatch):
    bad_report = {
        "overall_status": "PASS",
        "checks": {
            "04_rtx_rendering_capability": {"status": "PASS"},
            "10_camera_rgbd_frames": {"status": "NOT_VERIFIED"},
        },
    }
    bad_audit = audit_physics_only_report(bad_report)
    assert bad_audit["valid"] is False
    assert len(bad_audit["errors"]) == 2

    monkeypatch.setattr(
        qual_runner,
        "evaluate_runtime_compatibility",
        lambda **_kw: {"compatible": True, "status": "READY_FOR_SMOKE_TEST", "blocking_reasons": [], "warnings": []},
    )
    monkeypatch.setattr(
        qual_runner,
        "_collect_live_observations",
        lambda _out, physics_only=False: {
            "gpu_name": "NVIDIA L40S",
            "driver_version": "620.70.10",
            "cuda_available": True,
            "vulkan_initialized": None,
            "rtx_rendering_verified": None,
            "isaacsim_version": "5.1.0",
            "isaaclab_version": "2.3.2",
            "franka_initialized": True,
            "physics_stepped": True,
            "gravity_drop_m": 0.05,
            "contact_force_finite": True,
            "rgbd_frames_valid": None,
            "physics_only": physics_only,
            "failure_reason": None,
            "shutdown_error": None,
            "measurements": {"physics_only": physics_only},
        },
    )
    rc = qual_runner.main(
        [
            "--job-id",
            "phase045-phys-audit",
            "--output-dir",
            str(tmp_path),
            "--execute",
            "--physics-only",
            "--accept-nvidia-eula",
            "--eula-accepted-at",
            "2026-12-15T06:54:32Z",
            "--approve-remote-image-build",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "TEST_APPROVER",
        ]
    )
    assert rc == 1
    rep = json.loads((tmp_path / "phase03g_qualification_report.json").read_text(encoding="utf-8"))
    good_audit = audit_physics_only_report(rep)
    assert good_audit["valid"] is True
    assert good_audit["rtx_status"] == "NOT_VERIFIED"
    assert good_audit["rgbd_status"] == "NOT_VERIFIED"
    assert good_audit["overall_status"] == "NOT_VERIFIED"
