"""Phase 0.3A.2 fail-closed runtime preflight and static scene validation tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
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
    _read_isaaclab_git_commit,
    evaluate_runtime_compatibility,
)


def _valid_ubuntu_24gb_snapshot() -> HostSystemSnapshot:
    return HostSystemSnapshot(
        os_name="Linux",
        machine="x86_64",
        python_version="3.11.10",
        cpu_cores=16,
        disk_free_gib=120.0,
        distro_id="ubuntu",
        distro_version="22.04",
        glibc_version="2.35",
        nvidia_driver_version="580.65.06",
        system_ram_gib=32.0,
        gpu_name="NVIDIA GeForce RTX 4090",
        gpu_vram_mib=24576,
        isaacsim_version="5.1.0",
        isaaclab_version="2.3.2",
        isaaclab_repo_path="/home/user/IsaacLab",
        isaaclab_git_commit=PINNED_ISAACLAB_COMMIT,
    )


def test_runtime_preflight_accepts_complete_ubuntu_24gb_host():
    res = evaluate_runtime_compatibility(_valid_ubuntu_24gb_snapshot())
    assert res["compatible"] is True
    assert res["status"] == "READY_FOR_SMOKE_TEST"
    assert res["blocking_reasons"] == []
    assert res["warnings"] == []


@pytest.mark.parametrize(
    "gpu_name,vram_mib",
    [
        ("NVIDIA GeForce RTX 4090", 24576),
        ("NVIDIA L40S", 49152),
    ],
)
def test_runtime_preflight_accepts_supported_rt_gpus(gpu_name, vram_mib):
    snap = replace(_valid_ubuntu_24gb_snapshot(), gpu_name=gpu_name, gpu_vram_mib=vram_mib)
    res = evaluate_runtime_compatibility(snap)
    assert res["compatible"] is True
    assert res["status"] == "READY_FOR_SMOKE_TEST"


@pytest.mark.parametrize(
    "gpu_name,vram_mib,expected_substr",
    [
        ("NVIDIA A100-SXM4-80GB", 81920, "Unsupported non-RT GPU"),
        ("NVIDIA H100 80GB HBM3", 81920, "Unsupported non-RT GPU"),
        ("NVIDIA Custom Unknown Accelerator", 24576, "Unverified/unsupported GPU capability"),
        (None, 24576, "GPU model is missing/unverified"),
    ],
)
def test_runtime_preflight_rejects_non_rt_and_unknown_gpus(gpu_name, vram_mib, expected_substr):
    snap = replace(_valid_ubuntu_24gb_snapshot(), gpu_name=gpu_name, gpu_vram_mib=vram_mib)
    res = evaluate_runtime_compatibility(snap)
    assert res["compatible"] is False
    assert res["status"] == "BLOCKED"
    assert any(expected_substr in msg for msg in res["blocking_reasons"])


@pytest.mark.parametrize(
    "isaacsim_version,isaaclab_version",
    [
        ("5.1.0", "2.3.2"),
        ("5.1.0.0", "2.3.2"),
        ("5.1.0", "0.54.2"),
        ("5.1.0.0", "0.54.2"),
    ],
)
def test_runtime_preflight_accepts_pinned_isaac_version_formats(isaacsim_version, isaaclab_version):
    snap = replace(
        _valid_ubuntu_24gb_snapshot(),
        isaacsim_version=isaacsim_version,
        isaaclab_version=isaaclab_version,
    )
    res = evaluate_runtime_compatibility(snap)
    assert res["compatible"] is True
    assert res["status"] == "READY_FOR_SMOKE_TEST"
    assert res["blocking_reasons"] == []


@pytest.mark.parametrize(
    "field,val,expected_substr",
    [
        ("isaacsim_version", "5.0.0", "isaacsim version"),
        ("isaacsim_version", "5.2.0", "isaacsim version"),
        ("isaacsim_version", "installed", "isaacsim version"),
        ("isaacsim_version", None, "isaacsim version"),
        ("isaacsim_version", "unknown", "isaacsim version"),
        ("isaaclab_version", "2.2.0", "isaaclab version"),
        ("isaaclab_version", "installed", "isaaclab version"),
        ("isaaclab_version", None, "isaaclab version"),
        ("isaaclab_version", "unknown", "isaaclab version"),
        ("isaaclab_git_commit", "0" * 40, "isaaclab_git_commit"),
        ("isaaclab_git_commit", None, "isaaclab_git_commit"),
        ("system_ram_gib", None, "System RAM"),
        ("system_ram_gib", 31.99, "System RAM"),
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


@pytest.mark.parametrize(
    "bad_commit",
    [
        "0" * 40,
        None,
    ],
)
def test_runtime_preflight_rejects_isaaclab_internal_version_without_pinned_commit(bad_commit):
    snap = replace(
        _valid_ubuntu_24gb_snapshot(),
        isaacsim_version="5.1.0.0",
        isaaclab_version="0.54.2",
        isaaclab_git_commit=bad_commit,
    )
    res = evaluate_runtime_compatibility(snap)
    assert res["compatible"] is False
    assert res["status"] == "BLOCKED"
    assert any("isaaclab version" in msg for msg in res["blocking_reasons"])
    assert any("isaaclab_git_commit" in msg for msg in res["blocking_reasons"])


def test_actual_isaaclab_git_checkout_verification(tmp_path: Path, monkeypatch):
    import probe1_3d.runtime_preflight as rp_mod

    # Missing directory -> None
    assert _read_isaaclab_git_commit(tmp_path / "does_not_exist") is None
    # Plain directory -> None
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    assert _read_isaaclab_git_commit(non_git) is None

    # Real git repo at root
    repo = tmp_path / "IsaacLab"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "ci@horos.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "HOROS CI"], cwd=repo, check=True)
    (repo / "README.md").write_text("test", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL)

    # Nested non-Git directory inside the Git repo MUST be rejected (toplevel != supplied dir)
    nested_dir = repo / "subdir" / "not_a_repo"
    nested_dir.mkdir(parents=True)
    assert _read_isaaclab_git_commit(nested_dir) is None
    snap_nested = replace(
        _valid_ubuntu_24gb_snapshot(),
        isaaclab_repo_path=str(nested_dir),
        isaaclab_git_commit=_read_isaaclab_git_commit(nested_dir),
    )
    assert evaluate_runtime_compatibility(snap_nested)["status"] == "BLOCKED"

    # Genuine Git repo at incorrect commit -> BLOCKED
    actual_sha = _read_isaaclab_git_commit(repo)
    assert actual_sha is not None and len(actual_sha) == 40
    assert actual_sha != PINNED_ISAACLAB_COMMIT
    snap_wrong = replace(
        _valid_ubuntu_24gb_snapshot(),
        isaaclab_repo_path=str(repo),
        isaaclab_git_commit=actual_sha,
    )
    assert evaluate_runtime_compatibility(snap_wrong)["status"] == "BLOCKED"

    # Genuine Git repo at pinned commit -> READY_FOR_SMOKE_TEST
    monkeypatch.setattr(rp_mod, "PINNED_ISAACLAB_COMMIT", actual_sha)
    snap_ok = replace(
        _valid_ubuntu_24gb_snapshot(),
        isaaclab_repo_path=str(repo),
        isaaclab_git_commit=_read_isaaclab_git_commit(repo),
    )
    assert evaluate_runtime_compatibility(snap_ok)["status"] == "READY_FOR_SMOKE_TEST"


def test_static_scene_so3_and_finiteness_validation():
    cfg = IsaacLabPegInHoleEnvConfig()
    desc = build_isaac_lab_scene_descriptor(cfg)
    out = validate_static_scene_descriptor(desc)
    assert out["static_scene_valid"] is True
    assert out["live_physics_validated"] is False

    # 1. Rotation matrix with det(R) == +1.0 but NON-ORTHOGONAL (scaling diag(2, 0.5, 1))
    non_ortho = build_isaac_lab_scene_descriptor(cfg)
    non_ortho["cameras"]["wrist_rgbd"]["extrinsics"] = [
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.2],
        [0.0, 0.0, 0.0, 1.0],
    ]
    with pytest.raises(ValueError, match="not orthogonal"):
        validate_static_scene_descriptor(non_ortho)

    # 2. Reflection matrix (orthogonal but det(R) == -1)
    refl = build_isaac_lab_scene_descriptor(cfg)
    refl["cameras"]["workspace_rgbd"]["extrinsics"] = [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.3],
        [0.0, 0.0, 0.0, 1.0],
    ]
    with pytest.raises(ValueError, match="det\\(R\\) == \\+1"):
        validate_static_scene_descriptor(refl)

    # 3. NaN / Inf in every physical parameter category
    for section, key in [
        ("peg_rigid_body", "mass_kg"),
        ("peg_rigid_body", "length_m"),
        ("hole_fixture", "clearance_mm"),
        ("hole_fixture", "hole_depth_m"),
        ("physics_material", "static_friction"),
        ("physics_material", "restitution"),
    ]:
        for bad_val in (float("nan"), float("inf")):
            d_bad = build_isaac_lab_scene_descriptor(cfg)
            d_bad[section][key] = bad_val
            with pytest.raises(ValueError, match="finite"):
                validate_static_scene_descriptor(d_bad)

    # 4. NaN / Inf in camera depth bounds
    for bad_val in (float("nan"), float("inf")):
        d_cam = build_isaac_lab_scene_descriptor(cfg)
        d_cam["cameras"]["wrist_rgbd"]["min_depth_m"] = bad_val
        with pytest.raises(ValueError, match="finite"):
            validate_static_scene_descriptor(d_cam)

    # 5. Invalid wrench frame & units
    bad_w_frame = build_isaac_lab_scene_descriptor(cfg)
    bad_w_frame["wrench_interface"]["frame"] = "unknown_frame"
    with pytest.raises(ValueError, match="Invalid wrench_interface frame"):
        validate_static_scene_descriptor(bad_w_frame)

    bad_w_units = build_isaac_lab_scene_descriptor(cfg)
    bad_w_units["wrench_interface"]["units"] = ["kg"] * 6
    with pytest.raises(ValueError, match="Invalid wrench_interface units"):
        validate_static_scene_descriptor(bad_w_units)

    # 6. Invalid physics material range & missing peg_rigid_body
    bad_mat = build_isaac_lab_scene_descriptor(cfg, material=PhysicsMaterialConfig(static_friction=-1.0))
    with pytest.raises(ValueError, match="Invalid friction"):
        validate_static_scene_descriptor(bad_mat)

    no_peg = build_isaac_lab_scene_descriptor(cfg)
    del no_peg["peg_rigid_body"]
    with pytest.raises(ValueError, match="peg_rigid_body"):
        validate_static_scene_descriptor(no_peg)
