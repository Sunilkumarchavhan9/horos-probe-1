"""Phase 0.4.6 offline tests for NVIDIA Brev native Linux runtime preflight."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_3D = REPO_ROOT / "Research-003" / "src"
SCRIPTS_3D = REPO_ROOT / "Research-003" / "scripts"
for p in (str(SRC_3D), str(SCRIPTS_3D)):
    if p not in sys.path:
        sys.path.insert(0, p)

import brev_runtime_preflight as brev_pf  # noqa: E402
from probe1_3d.phase045_runtime_diagnosis import audit_physics_only_report  # noqa: E402
from probe1_3d.runtime_preflight import PINNED_ISAACLAB_COMMIT, HostSystemSnapshot  # noqa: E402


def _valid_brev_snapshot() -> HostSystemSnapshot:
    return HostSystemSnapshot(
        os_name="Linux",
        machine="x86_64",
        python_version="3.11.11",
        cpu_cores=16,
        disk_free_gib=150.0,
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


def _valid_brev_probe(tmp_path: Path) -> brev_pf.BrevHostProbe:
    return brev_pf.BrevHostProbe(
        kernel_release="6.8.0-45-generic",
        nvidia_kmod_loaded=True,
        docker_available=True,
        nvidia_container_runtime_available=True,
        vulkan_icd_files=("/usr/share/vulkan/icd.d/nvidia_icd.json",),
        persistent_dir=str(tmp_path),
        persistent_dir_writable=True,
        vulkaninfo_stdout="GPU0:\n\tdeviceName = NVIDIA L40S\n\tdriverName = NVIDIA\n",
        vulkaninfo_returncode=0,
    )


def test_brev_preflight_accepts_native_linux_l40s_r580_host(tmp_path: Path):
    res = brev_pf.evaluate_brev_host_readiness(
        snapshot=_valid_brev_snapshot(),
        brev_probe=_valid_brev_probe(tmp_path),
    )
    assert res["ready"] is True
    assert res["status"] == "READY_FOR_BREV_QUALIFICATION"
    assert res["blocking_reasons"] == []
    assert res["cloud_spend_usd"] == 0.0


def test_brev_preflight_blocks_gvisor_missing_kmod_and_non_rt_gpu(tmp_path: Path):
    res_gvisor = brev_pf.evaluate_brev_host_readiness(
        snapshot=_valid_brev_snapshot(),
        brev_probe=replace(_valid_brev_probe(tmp_path), kernel_release="4.19.0-gvisor", nvidia_kmod_loaded=False),
    )
    assert res_gvisor["ready"] is False
    assert res_gvisor["status"] == "BLOCKED"
    assert any("non-gVisor" in r for r in res_gvisor["blocking_reasons"])
    assert any("kernel module" in r for r in res_gvisor["blocking_reasons"])

    res_a100 = brev_pf.evaluate_brev_host_readiness(
        snapshot=replace(_valid_brev_snapshot(), gpu_name="NVIDIA A100-SXM4-80GB", gpu_vram_mib=81920),
        brev_probe=_valid_brev_probe(tmp_path),
    )
    assert res_a100["ready"] is False
    assert any("Unsupported non-RT GPU" in r for r in res_a100["blocking_reasons"])


def test_brev_preflight_host_only_mode_defers_container_packages_without_weakening_driver(tmp_path: Path):
    bare_host_snap = replace(
        _valid_brev_snapshot(),
        python_version="3.10.12",
        isaacsim_version=None,
        isaaclab_version=None,
        isaaclab_git_commit=None,
    )
    res = brev_pf.evaluate_brev_host_readiness(
        snapshot=bare_host_snap,
        brev_probe=_valid_brev_probe(tmp_path),
        host_only=True,
    )
    assert res["ready"] is True
    assert any("host_only deferred" in w for w in res["warnings"])

    bad_driver = brev_pf.evaluate_brev_host_readiness(
        snapshot=replace(bare_host_snap, nvidia_driver_version="550.54.14"),
        brev_probe=_valid_brev_probe(tmp_path),
        host_only=True,
    )
    assert bad_driver["ready"] is False
    assert any("NVIDIA driver" in r for r in bad_driver["blocking_reasons"])


def test_brev_preflight_cli_returns_nonzero_on_blocked_host_and_writes_json(tmp_path: Path):
    out_json = tmp_path / "brev_preflight.json"
    rc = brev_pf.main(
        [
            "--persistent-dir",
            str(tmp_path / "persist"),
            "--output-path",
            str(out_json),
        ]
    )
    # On Windows dev host, preflight must fail closed (rc == 1) and never falsely pass
    assert rc == 1
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["status"] == "BLOCKED"
    assert data["cloud_spend_usd"] == 0.0


def test_skipped_rtx_and_rgbd_cannot_falsely_pass_under_brev_audit():
    audit = audit_physics_only_report(
        {
            "overall_status": "PASS",
            "checks": {
                "04_rtx_rendering_capability": {"status": "NOT_VERIFIED"},
                "10_camera_rgbd_frames": {"status": "PASS"},
            },
        }
    )
    assert audit["valid"] is False
