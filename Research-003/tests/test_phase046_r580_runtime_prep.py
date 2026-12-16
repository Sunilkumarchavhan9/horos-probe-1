"""Regression tests for Phase 0.4.6 R580 driver enforcement, Dockerfile TERM fix, and Kit driver gate."""

from __future__ import annotations

from dataclasses import replace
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
from probe1_3d.runtime_preflight import (  # noqa: E402
    HostSystemSnapshot,
    PINNED_ISAACLAB_COMMIT,
    evaluate_runtime_compatibility,
)


def _r580_snapshot(**overrides) -> HostSystemSnapshot:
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


@pytest.mark.parametrize("driver_ver", ["580.65.06", "580.82.07", "580.105.08"])
def test_runtime_preflight_accepts_validated_r580_drivers(driver_ver: str) -> None:
    res = evaluate_runtime_compatibility(_r580_snapshot(nvidia_driver_version=driver_ver))
    assert res["status"] == "READY_FOR_SMOKE_TEST"
    assert res["blocking_reasons"] == []


@pytest.mark.parametrize("driver_ver", ["550.54.14", "595.112.13", "620.70.10"])
def test_runtime_preflight_rejects_non_r580_drivers(driver_ver: str) -> None:
    res = evaluate_runtime_compatibility(_r580_snapshot(nvidia_driver_version=driver_ver))
    assert res["status"] == "BLOCKED"
    assert any("580" in r for r in res["blocking_reasons"])


@pytest.mark.parametrize("driver_ver", ["595.112.13", "620.70.10"])
def test_brev_preflight_rejects_post_r580_drivers(tmp_path: Path, driver_ver: str) -> None:
    probe = brev_pf.BrevHostProbe(
        kernel_release="6.8.0-1073-aws",
        nvidia_kmod_loaded=True,
        docker_available=True,
        nvidia_container_runtime_available=True,
        vulkan_icd_files=("/etc/vulkan/icd.d/nvidia_icd.json",),
        persistent_dir=str(tmp_path),
        persistent_dir_writable=True,
    )
    res = brev_pf.evaluate_brev_host_readiness(
        snapshot=_r580_snapshot(nvidia_driver_version=driver_ver),
        brev_probe=probe,
        persistent_dir=tmp_path,
        require_vulkan=False,
    )
    assert res["ready"] is False
    assert res["status"] == "BLOCKED"
    assert any("R580" in r or "580" in r for r in res["blocking_reasons"])


def test_kit_args_do_not_bypass_driver_verification_by_default() -> None:
    assert qual_runner.build_isaaclab_kit_args() == ""
    assert qual_runner.build_isaaclab_kit_args(allow_driver_bypass=False) == ""
    assert qual_runner.build_isaaclab_kit_args(allow_driver_bypass=True) == "--/rtx/verifyDriverVersion/enabled=false"


def test_dockerfile_sets_term_xterm_and_preserves_pins() -> None:
    df = (REPO_ROOT / "Research-003" / "docker" / "Dockerfile.isaaclab23").read_text(encoding="utf-8")
    assert "TERM=xterm" in df
    assert "./isaaclab.sh --install" in df
    assert 'isaacsim[all,extscache]==5.1.0' in df
    assert f"ISAACLAB_COMMIT={PINNED_ISAACLAB_COMMIT}" in df
    assert "FRANKA_ROS_COMMIT=ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98" in df
    assert "Python-3.11.11.tar.xz" in df
