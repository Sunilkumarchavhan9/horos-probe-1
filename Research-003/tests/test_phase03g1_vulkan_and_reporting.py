"""Phase 0.3G.1 regression tests for Vulkan/X11 Dockerfile config and reliable qualification reporting."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_3D = REPO_ROOT / "Research-003" / "src"
SCRIPTS_3D = REPO_ROOT / "Research-003" / "scripts"
for p in (str(SRC_3D), str(SCRIPTS_3D)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_phase03g_qualification as qual_runner  # noqa: E402
from probe1_3d.phase03f_qualification import probe_vulkan_and_rtx_runtime  # noqa: E402
from probe1_3d.phase03g_qualification import verify_report_against_detached_manifest  # noqa: E402


def _ready_preflight() -> Dict[str, Any]:
    return {"compatible": True, "status": "READY_FOR_SMOKE_TEST", "blocking_reasons": [], "warnings": []}


def _base_live_args(output_dir: Path, job_id: str = "phase03g-test-job") -> list[str]:
    return [
        "--job-id",
        job_id,
        "--output-dir",
        str(output_dir),
        "--execute",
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


def test_dockerfile_includes_libxt_gl_and_vulkan_icd_fallback():
    df_text = (REPO_ROOT / "Research-003" / "docker" / "Dockerfile.isaaclab23").read_text(encoding="utf-8")
    assert "libxt6" in df_text
    assert "libegl1" in df_text
    assert "libglx-mesa0" in df_text
    assert "/etc/vulkan/icd.d/nvidia_icd.json" in df_text
    assert "NVIDIA_DRIVER_CAPABILITIES=all" in df_text


def test_vulkan_probe_rejects_incompatible_driver_and_missing_gpu():
    res_err = probe_vulkan_and_rtx_runtime(
        expected_gpu_name="NVIDIA L40S",
        vulkaninfo_stdout="ERROR: [Loader Message] vkCreateInstance: VkResult: ERROR_INCOMPATIBLE_DRIVER\n",
        vulkaninfo_returncode=1,
    )
    assert res_err.status == "FAIL"
    assert res_err.runtime_metadata["vulkan_initialized"] is False

    res_no_gpu = probe_vulkan_and_rtx_runtime(
        expected_gpu_name="NVIDIA L40S",
        vulkaninfo_stdout="GPU0:\n\tdeviceName = llvmpipe (LLVM 15.0.7, 256 bits)\n\tdriverName = llvmpipe\n",
        vulkaninfo_returncode=0,
    )
    assert res_no_gpu.status == "FAIL"
    assert res_no_gpu.runtime_metadata["nvidia_vulkan_driver_present"] is False


def test_container_graphics_probe_records_missing_icd_and_libxt(monkeypatch):
    monkeypatch.setattr(qual_runner.ctypes.util, "find_library", lambda _name: None)
    monkeypatch.setattr(
        qual_runner,
        "probe_vulkan_and_rtx_runtime",
        lambda **_kw: probe_vulkan_and_rtx_runtime(
            expected_gpu_name="NVIDIA L40S",
            vulkaninfo_stdout="",
            vulkaninfo_returncode=1,
        ),
    )
    env = qual_runner._probe_container_graphics_environment("NVIDIA L40S")
    assert env["vulkan_probe_status"] == "FAIL"
    assert env["vulkan_probe_metadata"]["vulkan_initialized"] is False
    if not Path("/lib/x86_64-linux-gnu/libXt.so.6").exists() and not Path("/usr/lib/x86_64-linux-gnu/libXt.so.6").exists():
        assert env["libxt_available"] is False


def test_report_persists_and_exits_nonzero_when_applauncher_or_sim_fails(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(qual_runner, "evaluate_runtime_compatibility", lambda **_kw: _ready_preflight())

    def _failing_launch():
        raise RuntimeError("VkResult: ERROR_INCOMPATIBLE_DRIVER")

    monkeypatch.setattr(qual_runner, "_launch_isaaclab_app", _failing_launch)
    monkeypatch.setattr(qual_runner, "_query_nvidia_smi", lambda: {"gpu_name": "NVIDIA L40S", "driver_version": "620.70.10"})

    rc = qual_runner.main(_base_live_args(tmp_path, job_id="phase03g-fail-launch"))
    assert rc == 1

    report_path = tmp_path / "phase03g_qualification_report.json"
    manifest_path = tmp_path / "phase03g_qualification_report.manifest.json"
    assert report_path.exists()
    assert manifest_path.exists()
    assert verify_report_against_detached_manifest(report_path, manifest_path).status == "PASS"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["job_id"] == "phase03g-fail-launch"
    assert report["overall_status"] == "FAIL"
    assert "ERROR_INCOMPATIBLE_DRIVER" in report["reason"]


def test_simulation_app_close_system_exit_does_not_prevent_report_or_nonzero_exit(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(qual_runner, "evaluate_runtime_compatibility", lambda **_kw: _ready_preflight())

    class _FakeApp:
        def close(self):
            raise SystemExit(0)

    monkeypatch.setattr(qual_runner, "_launch_isaaclab_app", lambda: _FakeApp())
    monkeypatch.setattr(qual_runner, "_query_nvidia_smi", lambda: {"gpu_name": "NVIDIA L40S", "driver_version": "620.70.10"})
    # SimulationContext import fails on CPU test host -> triggers except + finally simulation_app.close() SystemExit(0)
    rc = qual_runner.main(_base_live_args(tmp_path, job_id="phase03g-close-exit"))
    assert rc == 1

    report_path = tmp_path / "phase03g_qualification_report.json"
    manifest_path = tmp_path / "phase03g_qualification_report.manifest.json"
    assert report_path.exists()
    assert manifest_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["job_id"] == "phase03g-close-exit"
    assert report["overall_status"] == "FAIL"
    assert report["shutdown_error"] == "SystemExit: 0"
    assert verify_report_against_detached_manifest(report_path, manifest_path).status == "PASS"


def test_stale_report_is_archived_and_never_reused_for_new_job(tmp_path: Path, monkeypatch):
    old_report = tmp_path / "phase03g_qualification_report.json"
    old_manifest = tmp_path / "phase03g_qualification_report.manifest.json"
    old_report.write_text(json.dumps({"job_id": "phase03g-qual-01", "overall_status": "NOT_VERIFIED"}), encoding="utf-8")
    old_manifest.write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")

    monkeypatch.setattr(qual_runner, "evaluate_runtime_compatibility", lambda **_kw: _ready_preflight())
    monkeypatch.setattr(
        qual_runner,
        "_collect_live_observations",
        lambda _out: {
            "gpu_name": "NVIDIA L40S",
            "driver_version": "620.70.10",
            "cuda_available": True,
            "vulkan_initialized": True,
            "rtx_rendering_verified": True,
            "isaacsim_version": "5.1.0",
            "isaaclab_version": "2.3.2",
            "franka_initialized": True,
            "physics_stepped": True,
            "gravity_drop_m": 0.05,
            "contact_force_finite": True,
            "rgbd_frames_valid": True,
            "failure_reason": None,
            "shutdown_error": None,
            "measurements": {"ok": True},
        },
    )

    rc = qual_runner.main(_base_live_args(tmp_path, job_id="phase03g-qual-03"))
    assert rc == 0

    new_report = json.loads(old_report.read_text(encoding="utf-8"))
    assert new_report["job_id"] == "phase03g-qual-03"
    assert new_report["overall_status"] == "PASS"
    assert verify_report_against_detached_manifest(old_report, old_manifest).status == "PASS"

    archived = list((tmp_path / "archive").glob("phase03g-qual-01_*_phase03g_qualification_report.json"))
    assert len(archived) == 1
