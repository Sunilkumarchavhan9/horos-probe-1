"""Regression tests for Phase 0.4.8 R580 live validation workflow and stage gates."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import brev_runtime_preflight as brev_pf  # noqa: E402
import run_phase03g_qualification as qual_runner  # noqa: E402
from probe1_3d.phase03g_qualification import write_detached_sha256_manifest, verify_report_against_detached_manifest  # noqa: E402
from probe1_3d.phase048_r580_validation import (  # noqa: E402
    PHYSICS_ONLY_REQUIRED_PASS_CHECKS,
    classify_r580_host_preflight,
    is_r580_driver_compliant,
    run_non_provisioning_host_verification,
    should_proceed_to_operation_a,
)
from probe1_3d.runtime_preflight import HostSystemSnapshot, PINNED_ISAACLAB_COMMIT  # noqa: E402


def _valid_r580_snap(**overrides) -> HostSystemSnapshot:
    base = HostSystemSnapshot(
        os_name="Linux",
        machine="x86_64",
        python_version="3.11.11",
        cpu_cores=8,
        disk_free_gib=120.0,
        distro_id="ubuntu",
        distro_version="22.04",
        glibc_version="2.35",
        nvidia_driver_version="580.65.06",
        system_ram_gib=64.0,
        gpu_name="NVIDIA L40S",
        gpu_vram_mib=46068,
        isaacsim_version="5.1.0.0",
        isaaclab_version="0.54.2",
        isaaclab_repo_path="/opt/IsaacLab",
        isaaclab_git_commit=PINNED_ISAACLAB_COMMIT,
    )
    return replace(base, **overrides)


def _valid_brev_probe(tmp_path: Path) -> brev_pf.BrevHostProbe:
    return brev_pf.BrevHostProbe(
        kernel_release="6.8.0-1073-aws",
        nvidia_kmod_loaded=True,
        docker_available=True,
        nvidia_container_runtime_available=True,
        vulkan_icd_files=("/etc/vulkan/icd.d/nvidia_icd.json",),
        persistent_dir=str(tmp_path),
        persistent_dir_writable=True,
    )


def test_r580_lower_and_upper_bounds() -> None:
    assert is_r580_driver_compliant("580.65.06") is True
    assert is_r580_driver_compliant("580.999.999") is True
    assert is_r580_driver_compliant("580.65.05") is False
    assert is_r580_driver_compliant("550.54.14") is False
    assert is_r580_driver_compliant("581.0.0") is False
    assert is_r580_driver_compliant("595.112.13") is False
    assert is_r580_driver_compliant("620.70.10") is False


def test_missing_driver_and_missing_gpu_rejected(tmp_path: Path) -> None:
    probe = _valid_brev_probe(tmp_path)
    no_drv = run_non_provisioning_host_verification(
        snapshot=_valid_r580_snap(nvidia_driver_version=None),
        brev_probe=probe,
        persistent_dir=tmp_path,
        host_only=True,
    )
    assert no_drv["status"] == "DRIVER_MISMATCH"
    assert no_drv["ready"] is False

    no_gpu = run_non_provisioning_host_verification(
        snapshot=_valid_r580_snap(gpu_name=None, gpu_vram_mib=None),
        brev_probe=probe,
        persistent_dir=tmp_path,
        host_only=True,
    )
    assert no_gpu["status"] == "PREFLIGHT_FAILED"
    assert no_gpu["ready"] is False


def test_host_only_mode_does_not_provision_resources(tmp_path: Path) -> None:
    res = run_non_provisioning_host_verification(
        snapshot=_valid_r580_snap(python_version="3.12.0", isaacsim_version=None, isaaclab_version=None, isaaclab_git_commit=None),
        brev_probe=_valid_brev_probe(tmp_path),
        persistent_dir=tmp_path,
        host_only=True,
    )
    assert res["status"] == "PREFLIGHT_PASSED"
    assert res["host_status"] == "HOST_AVAILABLE"
    assert res["gpu_provisioned"] is False
    assert res["cloud_spend_usd"] == 0.0

    unavail = classify_r580_host_preflight(None, host_reachable=False)
    assert unavail["status"] == "HOST_UNAVAILABLE"
    assert unavail["gpu_provisioned"] is False


def test_authorization_gate_enforcement(tmp_path: Path) -> None:
    rc = qual_runner.main(["--physics-only", "--job-id", "phase048-auth-gate", "--output-dir", str(tmp_path)])
    assert rc == 0
    rep = json.loads((tmp_path / "phase03g_qualification_report.json").read_text(encoding="utf-8"))
    assert rep["overall_status"] == "BLOCKED_BY_APPROVAL"


def test_physics_only_failure_stops_operation_a() -> None:
    checks = {name: {"status": "PASS"} for name in PHYSICS_ONLY_REQUIRED_PASS_CHECKS}
    checks["04_rtx_rendering_capability"] = {"status": "NOT_VERIFIED"}
    checks["10_camera_rgbd_frames"] = {"status": "NOT_VERIFIED"}

    ok_blocked, reason_blocked = should_proceed_to_operation_a({"checks": checks}, full_qual_authorized=False)
    assert ok_blocked is False
    assert "BLOCKED_BY_APPROVAL" in reason_blocked

    ok_ready, _ = should_proceed_to_operation_a({"checks": checks}, full_qual_authorized=True)
    assert ok_ready is True

    failed_checks = dict(checks)
    failed_checks["08_physics_stepping"] = {"status": "FAIL"}
    ok_fail, reason_fail = should_proceed_to_operation_a({"checks": failed_checks}, full_qual_authorized=True)
    assert ok_fail is False
    assert "STOPPED" in reason_fail


def test_artifact_manifest_verification(tmp_path: Path) -> None:
    rep = tmp_path / "phase03g_qualification_report.json"
    man = tmp_path / "phase03g_qualification_report.manifest.json"
    rep.write_text('{"overall_status": "FAIL"}', encoding="utf-8")
    write_detached_sha256_manifest(rep, man)
    assert verify_report_against_detached_manifest(rep, man).status == "PASS"

    rep.write_text('{"overall_status": "PASS"}', encoding="utf-8")
    assert verify_report_against_detached_manifest(rep, man).status == "FAIL"
