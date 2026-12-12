"""Phase 0.3A runtime preflight and static scene validation tests."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_3D = REPO_ROOT / "Research-003" / "src"
if str(SRC_3D) not in sys.path:
    sys.path.insert(0, str(SRC_3D))

from probe1_3d.isaac_peginhole_env import (  # noqa: E402
    IsaacLabPegInHoleEnvConfig,
    build_isaac_lab_scene_descriptor,
    validate_static_scene_descriptor,
)
from probe1_3d.runtime_preflight import (  # noqa: E402
    HostSystemSnapshot,
    evaluate_runtime_compatibility,
)


def test_runtime_preflight_blocks_local_windows_or_low_vram():
    win_snap = HostSystemSnapshot(
        os_name="Windows",
        machine="AMD64",
        python_version="3.12.10",
        cpu_cores=12,
        disk_free_gb=217.43,
        gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
        gpu_vram_mib=6140,
        isaacsim_version=None,
        isaaclab_version=None,
    )
    res = evaluate_runtime_compatibility(win_snap)
    assert res["compatible"] is False
    assert res["status"] == "BLOCKED"
    assert len(res["blocking_reasons"]) >= 4


def test_runtime_preflight_accepts_target_ubuntu_24gb_host():
    linux_snap = HostSystemSnapshot(
        os_name="Linux",
        machine="x86_64",
        python_version="3.11.10",
        cpu_cores=16,
        disk_free_gb=120.0,
        gpu_name="NVIDIA GeForce RTX 4090",
        gpu_vram_mib=24576,
        isaacsim_version="5.1.0",
        isaaclab_version="2.3.2",
    )
    res = evaluate_runtime_compatibility(linux_snap)
    assert res["compatible"] is True
    assert res["status"] == "READY_FOR_SMOKE_TEST"
    assert res["blocking_reasons"] == []
    assert res["warnings"] == []


def test_static_scene_descriptor_validation():
    cfg = IsaacLabPegInHoleEnvConfig()
    desc = build_isaac_lab_scene_descriptor(cfg)
    out = validate_static_scene_descriptor(desc)
    assert out["static_scene_valid"] is True
    assert out["live_physics_validated"] is False
