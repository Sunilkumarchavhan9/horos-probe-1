"""Regression tests for Phase 0.3B.1 runtime pinning, real Franka scene spec, and sensor validation.

NOTE: These tests run on CPU without Isaac Sim installed. Any test that exercises
`build_isaac_lab_interactive_scene_cfg()` uses stubbed `isaaclab` modules to verify
configuration wiring only; live physics stepping and L40S rendering still require
an approved Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from probe1_3d.isaac_live_scene import (
    HoleFixtureSpec,
    LivePegInHoleSceneSpec,
    PegRigidBodySpec,
    TableSpec,
    build_isaac_lab_interactive_scene_cfg,
    validate_contact_and_wrench_outputs,
    validate_rgbd_sensor_output,
)
from probe1_3d.isaac_peginhole_env import PhysicsMaterialConfig
from probe1_3d.modal_sim_infra import (
    PINNED_PYTHON_SOURCE_SHA256,
    PINNED_PYTHON_VERSION,
    ModalSimInfraConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dockerfile_pins_exact_python_311_sha256_and_bounded_packages() -> None:
    dockerfile = (REPO_ROOT / "Research-003" / "docker" / "Dockerfile.isaaclab23").read_text(
        encoding="utf-8"
    )
    assert f"PYTHON_VERSION={PINNED_PYTHON_VERSION}" in dockerfile
    assert f"PYTHON_SOURCE_SHA256={PINNED_PYTHON_SOURCE_SHA256}" in dockerfile
    assert "sha256sum -c -" in dockerfile
    assert "pip==24.3.1" in dockerfile
    assert "setuptools==75.6.0" in dockerfile
    assert "wheel==0.45.1" in dockerfile
    assert "numpy==1.26.4" in dockerfile
    assert "h5py==3.12.1" in dockerfile
    assert "pytest==8.3.4" in dockerfile
    non_comment_lines = [
        line for line in dockerfile.splitlines() if not line.lstrip().startswith("#")
    ]
    assert all(">=" not in line for line in non_comment_lines)  # No unbounded pip version specs

    pins = ModalSimInfraConfig().pinned_versions()
    assert pins["python_version"] == "3.11.11"
    assert pins["python_source_sha256"] == PINNED_PYTHON_SOURCE_SHA256


def test_live_scene_spec_and_hollow_hole_geometry() -> None:
    spec = LivePegInHoleSceneSpec()
    summary = spec.summary()
    assert summary["hole_walls"] == ["wall_pos_x", "wall_neg_x", "wall_pos_y", "wall_neg_y"]
    assert summary["peg"]["mass_kg"] == pytest.approx(0.350)

    walls = spec.hole.wall_cuboids()
    assert len(walls) == 4
    # Inner gap between wall_pos_x and wall_neg_x equals 2 * hole_radius_m
    pos_x_size, pos_x_center = walls["wall_pos_x"]
    neg_x_size, neg_x_center = walls["wall_neg_x"]
    inner_gap_x = (pos_x_center[0] - 0.5 * pos_x_size[0]) - (neg_x_center[0] + 0.5 * neg_x_size[0])
    assert inner_gap_x == pytest.approx(2.0 * spec.hole.hole_radius_m)

    with pytest.raises(ValueError, match="mass_kg"):
        PegRigidBodySpec(mass_kg=float("nan"))
    with pytest.raises(ValueError, match="strictly exceed"):
        LivePegInHoleSceneSpec(hole=HoleFixtureSpec(hole_radius_m=0.010), peg=PegRigidBodySpec(radius_m=0.010))
    with pytest.raises(ValueError, match="dynamic_friction"):
        LivePegInHoleSceneSpec(material=PhysicsMaterialConfig(static_friction=0.3, dynamic_friction=0.5))
    with pytest.raises(ValueError, match="contact_offset_m"):
        LivePegInHoleSceneSpec(material=PhysicsMaterialConfig(contact_offset_m=0.001, rest_offset_m=0.001))
    with pytest.raises(ValueError, match="size_xyz"):
        TableSpec(size_xyz=(1.0, 0.0, 0.05))


def test_interactive_scene_cfg_wiring_with_mocked_isaaclab(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify InteractiveSceneCfg wiring using mocked Isaac Lab classes (CPU-only)."""

    class _CfgObj:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def replace(self, **kwargs):
            merged = dict(self.__dict__)
            merged.update(kwargs)
            return _CfgObj(**merged)

    class _InteractiveSceneCfg:
        def __init__(self, num_envs: int = 1, env_spacing: float = 2.0):
            self.num_envs = num_envs
            self.env_spacing = env_spacing

    class _RigidObjectCfg(_CfgObj):
        class InitialStateCfg(_CfgObj):
            pass

    class _CameraCfg(_CfgObj):
        class OffsetCfg(_CfgObj):
            pass

    sim_mod = ModuleType("isaaclab.sim")
    sim_mod.RigidBodyMaterialCfg = _CfgObj  # type: ignore[attr-defined]
    sim_mod.CollisionPropertiesCfg = _CfgObj  # type: ignore[attr-defined]
    sim_mod.RigidBodyPropertiesCfg = _CfgObj  # type: ignore[attr-defined]
    sim_mod.MassPropertiesCfg = _CfgObj  # type: ignore[attr-defined]
    sim_mod.CuboidCfg = _CfgObj  # type: ignore[attr-defined]
    sim_mod.CylinderCfg = _CfgObj  # type: ignore[attr-defined]
    sim_mod.DomeLightCfg = _CfgObj  # type: ignore[attr-defined]
    sim_mod.PinholeCameraCfg = _CfgObj  # type: ignore[attr-defined]

    assets_mod = ModuleType("isaaclab.assets")
    assets_mod.ArticulationCfg = _CfgObj  # type: ignore[attr-defined]
    assets_mod.AssetBaseCfg = _CfgObj  # type: ignore[attr-defined]
    assets_mod.RigidObjectCfg = _RigidObjectCfg  # type: ignore[attr-defined]

    scene_mod = ModuleType("isaaclab.scene")
    scene_mod.InteractiveSceneCfg = _InteractiveSceneCfg  # type: ignore[attr-defined]

    sensors_mod = ModuleType("isaaclab.sensors")
    sensors_mod.CameraCfg = _CameraCfg  # type: ignore[attr-defined]
    sensors_mod.ContactSensorCfg = _CfgObj  # type: ignore[attr-defined]

    utils_mod = ModuleType("isaaclab.utils")
    utils_mod.configclass = lambda cls: cls  # type: ignore[attr-defined]

    franka_mod = ModuleType("isaaclab_assets.robots.franka")
    franka_mod.FRANKA_PANDA_CFG = _CfgObj(prim_path="{ENV_REGEX_NS}/Robot", spawn=_CfgObj(activate_contact_sensors=False))  # type: ignore[attr-defined]

    isaaclab_root = ModuleType("isaaclab")
    isaaclab_assets_root = ModuleType("isaaclab_assets")
    isaaclab_robots_root = ModuleType("isaaclab_assets.robots")

    for name, mod in {
        "isaaclab": isaaclab_root,
        "isaaclab.sim": sim_mod,
        "isaaclab.assets": assets_mod,
        "isaaclab.scene": scene_mod,
        "isaaclab.sensors": sensors_mod,
        "isaaclab.utils": utils_mod,
        "isaaclab_assets": isaaclab_assets_root,
        "isaaclab_assets.robots": isaaclab_robots_root,
        "isaaclab_assets.robots.franka": franka_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    spec = LivePegInHoleSceneSpec(enable_cameras=True)
    scene_cfg = build_isaac_lab_interactive_scene_cfg(spec, num_envs=1, env_spacing=2.0)

    assert scene_cfg.num_envs == 1
    assert scene_cfg.light.prim_path == "/World/DomeLight"
    assert scene_cfg.robot.spawn.activate_contact_sensors is True
    assert scene_cfg.peg.spawn.mass_props.mass == pytest.approx(0.350)
    assert scene_cfg.peg.spawn.radius == pytest.approx(0.010)
    assert scene_cfg.peg.spawn.height == pytest.approx(0.060)
    assert scene_cfg.peg_contact_sensor.prim_path == spec.peg.prim_path
    assert scene_cfg.wrist_rgbd.width == 320
    assert scene_cfg.wrist_rgbd.height == 180
    assert scene_cfg.wrist_rgbd.spawn.focal_length == pytest.approx(24.0)
    assert scene_cfg.wrist_rgbd.offset.convention == "ros"
    assert scene_cfg.workspace_rgbd.width == 320
    assert scene_cfg.workspace_rgbd.height == 180
    assert scene_cfg.workspace_rgbd.spawn.focal_length == pytest.approx(24.0)
    assert scene_cfg.workspace_rgbd.offset.convention == "ros"


def test_sensor_output_validation_and_honest_unimplemented_reporting() -> None:
    valid_cam = SimpleNamespace(
        data=SimpleNamespace(
            output={
                "rgb": np.zeros((1, 180, 320, 3), dtype=np.uint8),
                "distance_to_image_plane": np.full((1, 180, 320), 0.45, dtype=np.float32),
            }
        )
    )
    res = validate_rgbd_sensor_output(valid_cam, expected_height=180, expected_width=320)
    assert res["passed"] is True
    assert res["status"] == "PASSED"
    assert res["depth_nonnegative"] is True

    neg_depth_cam = SimpleNamespace(
        data=SimpleNamespace(
            output={
                "rgb": np.zeros((1, 180, 320, 3), dtype=np.uint8),
                "distance_to_image_plane": np.full((1, 180, 320), -0.1, dtype=np.float32),
            }
        )
    )
    res_neg = validate_rgbd_sensor_output(neg_depth_cam, expected_height=180, expected_width=320)
    assert res_neg["passed"] is False
    assert res_neg["depth_nonnegative"] is False

    contact_sensor = SimpleNamespace(
        data=SimpleNamespace(net_forces_w=np.array([[[0.0, 0.0, 3.5]]], dtype=np.float32))
    )
    cw_report = validate_contact_and_wrench_outputs(
        contact_sensor_obj=contact_sensor,
        wrench_6d=None,
        tactile_array=None,
    )
    assert cw_report["contact_sensor"]["passed"] is True
    assert cw_report["contact_sensor"]["max_force_norm_n"] == pytest.approx(3.5)
    assert cw_report["wrench_6d"]["passed"] is False
    assert cw_report["wrench_6d"]["status"] == "NOT_IMPLEMENTED"
    assert cw_report["tactile_sensor"]["passed"] is False
    assert cw_report["tactile_sensor"]["status"] == "NOT_IMPLEMENTED"

    # Valid 6-axis wrench passes when explicitly provided; NaN contact force fails.
    bad_cs = SimpleNamespace(
        data=SimpleNamespace(net_forces_w=np.array([[[np.nan, 0.0, 1.0]]], dtype=np.float32))
    )
    cw_report_2 = validate_contact_and_wrench_outputs(
        contact_sensor_obj=bad_cs,
        wrench_6d=np.zeros((1, 6), dtype=np.float32),
        tactile_array=None,
    )
    assert cw_report_2["contact_sensor"]["passed"] is False
    assert cw_report_2["wrench_6d"]["passed"] is True
    assert cw_report_2["tactile_sensor"]["status"] == "NOT_IMPLEMENTED"


def test_modal_app_mounts_research003_and_kit_cache_env() -> None:
    app_src = (REPO_ROOT / "Research-003" / "scripts" / "modal_sim_app.py").read_text(
        encoding="utf-8"
    )
    assert "add_local_dir(" in app_src
    assert "/workspace/horos-probe-1/Research-003" in app_src
    assert "XDG_CACHE_HOME" in app_src
    assert "OMNI_CACHE_DIR" in app_src
