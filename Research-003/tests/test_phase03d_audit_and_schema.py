"""Phase 0.3D separated validation tests: static config, mocked API, and live runtime.

Tests are explicitly separated into:
1. Static configuration & schema tests (CPU, no mocks)
2. Mocked Isaac Lab API tests (CPU, stubbed `isaaclab` modules — NOT live runtime proof)
3. Actual Isaac Sim runtime tests (skipped unless Isaac Sim / Isaac Lab is installed)
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from probe1_3d.isaac_live_scene import (
    HoleFixtureSpec,
    LivePegInHoleSceneSpec,
    PegRigidBodySpec,
    TableSpec,
    build_isaac_lab_interactive_scene_cfg,
)
from probe1_3d.trajectory_schema import (
    TRAJECTORY_SCHEMA_VERSION,
    ContactObservationRecord,
    RobotStateRecord,
    TrajectoryRecord,
    TrajectoryStepRecord,
)


def _has_live_isaaclab() -> bool:
    for mod in ("isaacsim", "isaaclab"):
        try:
            importlib.import_module(mod)
        except Exception:
            return False
    return True


# =============================================================================
# 1. STATIC CONFIGURATION & SCHEMA TESTS (CPU-ONLY, NO MOCKS)
# =============================================================================


def test_static_franka_peg_hole_geometry_and_non_intersection() -> None:
    spec = LivePegInHoleSceneSpec()
    # Table top at z = 0.000 m
    table_top_z = spec.table.center_xyz[2] + 0.5 * spec.table.size_xyz[2]
    assert table_top_z == pytest.approx(0.0)

    # Hole walls rest flush on table top (z in [0.0, 0.035])
    walls = spec.hole.wall_cuboids()
    assert len(walls) == 4
    for size_xyz, center_xyz in walls.values():
        wall_bottom_z = center_xyz[2] - 0.5 * size_xyz[2]
        assert wall_bottom_z == pytest.approx(table_top_z)

    # Initial peg bottom (0.120 - 0.030 = 0.090 m) clears hole top (0.035 m)
    peg_bottom_z = spec.peg.init_pos_xyz[2] - 0.5 * spec.peg.length_m
    assert peg_bottom_z > spec.hole.hole_depth_m
    assert spec.hole.hole_radius_m > spec.peg.radius_m


def test_static_trajectory_schema_validation_and_units() -> None:
    robot_state = RobotStateRecord(
        joint_positions=np.zeros((7,), dtype=np.float32),
        joint_velocities=np.zeros((7,), dtype=np.float32),
        end_effector_pose=np.eye(4, dtype=np.float32),
    )
    contact_obs = ContactObservationRecord(
        peg_net_force_w=np.zeros((3,), dtype=np.float32),
    )
    assert contact_obs.wrench_6d_status == "NOT_IMPLEMENTED"
    assert contact_obs.tactile_sensor_status == "NOT_IMPLEMENTED"

    step0 = TrajectoryStepRecord(
        timestamp=0.0,
        robot_state=robot_state,
        action=np.zeros((5, 6), dtype=np.float32),
        peg_pose=np.eye(4, dtype=np.float32),
        hole_pose=np.eye(4, dtype=np.float32),
        contact_observations=contact_obs,
        rgb_observation={"wrist_rgbd": (180, 320, 3), "workspace_rgbd": (180, 320, 3)},
        depth_observation={"wrist_rgbd": (180, 320), "workspace_rgbd": (180, 320)},
        task_phase="approach",
        recovery_action=False,
    )
    traj = TrajectoryRecord(
        trajectory_id="traj_schema_check_001",
        environment_id="probe1_franka_peginhole_v1",
        simulation_version="isaacsim_5.1.0_isaaclab_v2.3.2",
        random_seed=3402026,
        steps=(step0,),
        success_label=False,
        failure_label="unexecuted_schema_validation_only",
        termination_reason="timeout",
    )
    meta = traj.to_metadata_summary()
    assert meta["schema_version"] == TRAJECTORY_SCHEMA_VERSION
    assert meta["random_seed"] == 3402026

    # Reject non-finite joint positions, invalid task_phase, and mismatched success/failure labels
    with pytest.raises(ValueError, match="finite"):
        RobotStateRecord(
            joint_positions=np.full((7,), np.nan, dtype=np.float32),
            joint_velocities=np.zeros((7,), dtype=np.float32),
            end_effector_pose=np.eye(4, dtype=np.float32),
        )
    with pytest.raises(ValueError, match="task_phase"):
        TrajectoryStepRecord(
            timestamp=0.0,
            robot_state=robot_state,
            action=np.zeros((5, 6), dtype=np.float32),
            peg_pose=np.eye(4, dtype=np.float32),
            hole_pose=np.eye(4, dtype=np.float32),
            contact_observations=contact_obs,
            rgb_observation={"wrist_rgbd": (180, 320, 3), "workspace_rgbd": (180, 320, 3)},
            depth_observation={"wrist_rgbd": (180, 320), "workspace_rgbd": (180, 320)},
            task_phase="invalid_phase",
        )
    with pytest.raises(ValueError, match="failure_label"):
        TrajectoryRecord(
            trajectory_id="traj_bad_002",
            environment_id="probe1_franka_peginhole_v1",
            simulation_version="isaacsim_5.1.0_isaaclab_v2.3.2",
            random_seed=1,
            steps=(step0,),
            success_label=True,
            failure_label="should_be_none",
            termination_reason="success",
        )


def test_static_deterministic_spec_reproducibility() -> None:
    s1 = LivePegInHoleSceneSpec()
    s2 = LivePegInHoleSceneSpec()
    assert s1.summary() == s2.summary()
    assert HoleFixtureSpec().wall_cuboids() == s2.hole.wall_cuboids()
    assert PegRigidBodySpec() == s2.peg
    assert TableSpec() == s2.table


# =============================================================================
# 2. MOCKED API TESTS (STUBBED ISAAC LAB — NOT LIVE RUNTIME PROOF)
# =============================================================================


def test_mocked_isaaclab_lifecycle_and_camera_disable(monkeypatch: pytest.MonkeyPatch) -> None:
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
    for attr in (
        "RigidBodyMaterialCfg",
        "CollisionPropertiesCfg",
        "RigidBodyPropertiesCfg",
        "MassPropertiesCfg",
        "CuboidCfg",
        "CylinderCfg",
        "DomeLightCfg",
        "PinholeCameraCfg",
    ):
        setattr(sim_mod, attr, _CfgObj)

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

    for name, mod in {
        "isaaclab": ModuleType("isaaclab"),
        "isaaclab.sim": sim_mod,
        "isaaclab.assets": assets_mod,
        "isaaclab.scene": scene_mod,
        "isaaclab.sensors": sensors_mod,
        "isaaclab.utils": utils_mod,
        "isaaclab_assets": ModuleType("isaaclab_assets"),
        "isaaclab_assets.robots": ModuleType("isaaclab_assets.robots"),
        "isaaclab_assets.robots.franka": franka_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    cfg_no_cam = build_isaac_lab_interactive_scene_cfg(
        LivePegInHoleSceneSpec(enable_cameras=False),
        num_envs=1,
    )
    assert cfg_no_cam.wrist_rgbd is None
    assert cfg_no_cam.workspace_rgbd is None
    assert cfg_no_cam.peg_contact_sensor.filter_prim_paths_expr == [
        "{ENV_REGEX_NS}/HoleFixture/wall_pos_x",
        "{ENV_REGEX_NS}/HoleFixture/wall_neg_x",
        "{ENV_REGEX_NS}/HoleFixture/wall_pos_y",
        "{ENV_REGEX_NS}/HoleFixture/wall_neg_y",
    ]


# =============================================================================
# 3. ACTUAL ISAAC SIM RUNTIME TESTS (SKIPPED WITHOUT LIVE SIMULATOR)
# =============================================================================


@pytest.mark.skipif(not _has_live_isaaclab(), reason="Requires live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime")
def test_live_isaaclab_smoke_runtime_placeholder() -> None:  # pragma: no cover - requires live runtime
    """Placeholder gate: live simulation tests must only pass inside a real Isaac Sim runtime."""
    from isaaclab.sim import SimulationCfg  # type: ignore

    assert SimulationCfg(dt=0.002, device="cuda:0").dt == 0.002
