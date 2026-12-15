"""Phase 0.3G.3.1 regression tests for crash-safe out-of-process qualification supervisor."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_3D = REPO_ROOT / "Research-003" / "src"
SCRIPTS_3D = REPO_ROOT / "Research-003" / "scripts"
for p in (str(SRC_3D), str(SCRIPTS_3D)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_phase03g_qualification as qual_runner  # noqa: E402
from probe1_3d.isaac_live_scene import LivePegInHoleSceneSpec  # noqa: E402
from probe1_3d.phase03g_qualification import verify_report_against_detached_manifest  # noqa: E402


def _ready_preflight() -> Dict[str, Any]:
    return {"compatible": True, "status": "READY_FOR_SMOKE_TEST", "blocking_reasons": [], "warnings": []}


def _supervisor_args(output_dir: Path, job_id: str) -> list[str]:
    return [
        "--supervised",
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


def test_supervisor_survives_child_sigsegv_and_writes_verified_fail_report(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(qual_runner, "evaluate_runtime_compatibility", lambda **_kw: _ready_preflight())
    monkeypatch.setattr(qual_runner, "_query_nvidia_smi", lambda: {"gpu_name": "NVIDIA L40S", "driver_version": "620.70.10"})

    class _CrashedProc:
        def wait(self) -> int:
            return -11  # SIGSEGV

    def _fake_popen(cmd, stdout=None, stderr=None, text=True):
        assert "--worker-child" in cmd
        if stdout is not None:
            stdout.write("[INFO][AppLauncher]: Using device: cuda:0\n")
            stdout.flush()
        if stderr is not None:
            stderr.write("[Fatal] [carb.crashreporter-breakpad.plugin] librtx.scenedb.plugin.so\n")
            stderr.flush()
        return _CrashedProc()

    monkeypatch.setattr(qual_runner.subprocess, "Popen", _fake_popen)

    rc = qual_runner.main(_supervisor_args(tmp_path, "phase03g-sigsegv-test"))
    assert rc == 1

    meta_path = tmp_path / "phase03g_execution_metadata.json"
    report_path = tmp_path / "phase03g_qualification_report.json"
    manifest_path = tmp_path / "phase03g_qualification_report.manifest.json"
    assert meta_path.exists()
    assert report_path.exists()
    assert manifest_path.exists()
    assert verify_report_against_detached_manifest(report_path, manifest_path).status == "PASS"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["job_id"] == "phase03g-sigsegv-test"
    assert report["overall_status"] == "FAIL"
    assert report["child_process"]["returncode"] == -11
    assert report["child_process"]["signal"] in ("SIGSEGV", "SIG11")
    assert "librtx.scenedb.plugin.so" in report["child_process"]["stderr_tail"]
    assert report["checks"]["05_isaac_sim_startup"]["status"] == "NOT_VERIFIED"


def test_supervisor_survives_real_abnormal_child_exit_and_rejects_stale_report(tmp_path: Path, monkeypatch):
    old_report = tmp_path / "phase03g_qualification_report.json"
    old_manifest = tmp_path / "phase03g_qualification_report.manifest.json"
    old_report.write_text(json.dumps({"job_id": "phase03g-qual-01", "overall_status": "PASS"}), encoding="utf-8")
    old_manifest.write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")

    monkeypatch.setattr(qual_runner, "evaluate_runtime_compatibility", lambda **_kw: _ready_preflight())
    orig_popen = subprocess.Popen

    def _real_crashing_child(cmd, stdout=None, stderr=None, text=True):
        # Launch a real Python subprocess that writes stderr and aborts with os._exit(139) without writing a report
        return orig_popen(
            [
                sys.executable,
                "-c",
                "import os, sys; sys.stderr.write('simulated native abort\\n'); sys.stderr.flush(); os._exit(139)",
            ],
            stdout=stdout,
            stderr=stderr,
            text=text,
        )

    monkeypatch.setattr(qual_runner.subprocess, "Popen", _real_crashing_child)

    rc = qual_runner.main(_supervisor_args(tmp_path, "phase03g-qual-04"))
    assert rc == 1

    new_report = json.loads(old_report.read_text(encoding="utf-8"))
    assert new_report["job_id"] == "phase03g-qual-04"
    assert new_report["overall_status"] == "FAIL"
    assert new_report["child_process"]["returncode"] == 139
    assert "simulated native abort" in new_report["child_process"]["stderr_tail"]
    assert verify_report_against_detached_manifest(old_report, old_manifest).status == "PASS"

    archived = list((tmp_path / "archive").glob("phase03g-qual-01_*_phase03g_qualification_report.json"))
    assert len(archived) == 1


def test_physics_only_flag_skips_rgbd_and_leaves_rgbd_checks_not_verified(tmp_path: Path, monkeypatch):
    spec_phys_only = LivePegInHoleSceneSpec(enable_cameras=False)
    assert spec_phys_only.enable_cameras is False

    monkeypatch.setattr(qual_runner, "evaluate_runtime_compatibility", lambda **_kw: _ready_preflight())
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

    rc = qual_runner.main([*_supervisor_args(tmp_path, "phase03g-phys-only"), "--worker-child", "--physics-only"])
    # Physics-only leaves RGB-D & RTX NOT_VERIFIED so overall_status != PASS -> rc == 1
    assert rc == 1
    rep = json.loads((tmp_path / "phase03g_qualification_report.json").read_text(encoding="utf-8"))
    assert rep["overall_status"] == "NOT_VERIFIED"
    assert rep["checks"]["07_franka_scene_initialization"]["status"] == "PASS"
    assert rep["checks"]["09_gravity_and_contact_measurable"]["status"] == "PASS"
    assert rep["checks"]["10_camera_rgbd_frames"]["status"] == "NOT_VERIFIED"
