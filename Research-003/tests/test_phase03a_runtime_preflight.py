"""Phase 0.3A.1 fail-closed runtime preflight and static scene validation tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_3D = REPO_ROOT / "Research-003" / "src"
if str(SRC_3D) not in sys.path:
    sys.path.insert(0, str(SRC_3D))

from probe1_3d.isaac_peginhole_env import (  # noqa: E402
    IsaacLabPegInHoleEnvConfig,
    PhysicsMaterialConfig,
    build_isaac_lab_scene_descriptor,
    validate_static_scene_descriptor,
)
from probe1_3d.runtime_preflight import (  # noqa: E402
    PINNED_ISAACLAB_COMMIT,
    HostSystemSnapshot,
    evaluate_runtime_compatibility,
)


def _valid_ubuntu_24gb_snapshot() -> HostSystemSnapshot:
    return HostSystemSnapshot(
        os_name="Linux",
        machine="x86_64",
        python_version="3.11.10",
        cpu_cores=16,
        disk_free_gb=120.0,
        distro_id="ubuntu",
        distro_version="22.04",
        glibc_version="2.35",
        nvidia_driver_version="580.65.06",
        system_ram_gb=64.0,
        gpu_name="NVIDIA GeForce RTX 4090",
        gpu_vram_mib=24576,
        isaacsim_version="5.1.0",
        isaaclab_version="2.3.2",
        isaaclab_git_commit=PINNED_ISAACLAB_COMMIT,
    )


def test_runtime_preflight_accepts_complete_ubuntu_24gb_host():
    res = evaluate_runtime_compatibility(_valid_ubuntu_24gb_snapshot())
    assert res["compatible"] is True
    assert res["status"] == "READY_FOR_SMOKE_TEST"
    assert res["blocking_reasons"] == []
    assert res["warnings"] == []


@pytest.mark.parametrize(
    "field,val,expected_substr",
    [
        ("isaacsim_version", "5.0.0", "isaacsim version"),
        ("isaacsim_version", "installed", "isaacsim version"),
        ("isaaclab_version", "2.2.0", "isaaclab version"),
        ("isaaclab_version", "installed", "isaaclab version"),
        ("isaaclab_git_commit", "deadbeef", "isaaclab_git_commit"),
        ("isaaclab_git_commit", None, "isaaclab_git_commit"),
        ("system_ram_gb", None, "System RAM"),
        ("system_ram_gb", 16.0, "System RAM"),
        ("distro_version", "20.04", "Unsupported/unverified Linux distro"),
        ("distro_id", None, "Unsupported/unverified Linux distro"),
        ("glibc_version", None, "glibc"),
        ("glibc_version", "2.31", "glibc"),
        ("nvidia_driver_version", None, "NVIDIA driver"),
        ("nvidia_driver_version", "550.54.14", "NVIDIA driver"),
        ("gpu_vram_mib", 6140, "GPU VRAM"),
        ("gpu_vram_mib", None, "GPU VRAM"),
    ],
)
def test_runtime_preflight_fail_closed_negative_cases(field, val, expected_substr):
    snap = replace(_valid_ubuntu_24gb_snapshot(), **{field: val})
    res = evaluate_runtime_compatibility(snap)
    assert res["compatible"] is False
    assert res["status"] == "BLOCKED"
    assert any(expected_substr in msg for msg in res["blocking_reasons"])


def test_static_scene_descriptor_valid_and_negative_cases():
    cfg = IsaacLabPegInHoleEnvConfig()
    desc = build_isaac_lab_scene_descriptor(cfg)
    out = validate_static_scene_descriptor(desc)
    assert out["static_scene_valid"] is True
    assert out["live_physics_validated"] is False

    # Invalid physics material: negative static friction
    bad_mat_desc = build_isaac_lab_scene_descriptor(cfg, material=PhysicsMaterialConfig(static_friction=-1.0))
    with pytest.raises(ValueError, match="Invalid friction"):
        validate_static_scene_descriptor(bad_mat_desc)

    # Invalid physics material: dynamic > static
    bad_dyn_desc = build_isaac_lab_scene_descriptor(
        cfg, material=PhysicsMaterialConfig(static_friction=0.3, dynamic_friction=0.6)
    )
    with pytest.raises(ValueError, match="Invalid friction"):
        validate_static_scene_descriptor(bad_dyn_desc)

    # Missing peg rigid-body descriptor
    no_peg_desc = build_isaac_lab_scene_descriptor(cfg)
    del no_peg_desc["peg_rigid_body"]
    with pytest.raises(ValueError, match="peg_rigid_body"):
        validate_static_scene_descriptor(no_peg_desc)

    # Invalid camera intrinsics (NaN)
    bad_cam_desc = build_isaac_lab_scene_descriptor(cfg)
    bad_cam_desc["cameras"]["wrist_rgbd"]["intrinsics"][0][0] = float("nan")
    with pytest.raises(ValueError, match="Invalid intrinsics"):
        validate_static_scene_descriptor(bad_cam_desc)

    # Invalid camera extrinsics (non-SO(3) / corrupted bottom row)
    bad_ext_desc = build_isaac_lab_scene_descriptor(cfg)
    bad_ext_desc["cameras"]["workspace_rgbd"]["extrinsics"][3][0] = 1.0
    with pytest.raises(ValueError, match="Extrinsics bottom row"):
        validate_static_scene_descriptor(bad_ext_desc)
