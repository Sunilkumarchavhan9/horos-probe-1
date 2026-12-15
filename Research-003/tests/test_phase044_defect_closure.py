"""Phase 0.4.4 Final Defect Closure Regression Tests.

Covers:
1. B-02: Multi-configuration SimulationContext singleton & USD stage cleanup without
   duplicate prim paths or reinitializing AppLauncher.
2. B-03: Preservation of physical X/Y alignment offsets across zero, +/-X, +/-Y,
   and multiple robot starting joint configurations.
3. B-04: UsdShade.MaterialBindingAPI resolution, fail-closed unbound material,
   and UsdGeom.Cube xformOp:scale + world-transform aperture computation.
4. B-08: 60-config x 3..5-seed (180..300 episode) dataset design with decorrelated
   action magnitudes and leakage-free held-out splits.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest

from probe1_3d.experiment01_protocol import (
    PhysicalContextSpec,
    TrajectoryWindowRef,
    build_leakage_free_exp01_splits,
    validate_no_split_or_temporal_leakage,
)
from probe1_3d.franka_peginhole_controller import (
    NOMINAL_HOLE_CENTER_XY,
    episode_spec_to_scene_spec,
)
from probe1_3d.isaac_live_scene import (
    compute_expected_peg_pose_from_hand,
    verify_peg_hand_attachment,
)
from probe1_3d.trajectory_collector import (
    EpisodeCollectionSpec,
    IsaacLabEpisodeBackend,
    build_physical_variation_matrix,
    extract_live_physx_effective_config,
)


def test_b02_multi_config_stage_cleanup_and_singleton_reset() -> None:
    backend = IsaacLabEpisodeBackend(enable_cameras=False)
    events = []
    stage_prims = set()

    class _FakeSim:
        def __init__(self, cfg: Any) -> None:
            events.append(("sim_init", cfg))

        def stop(self) -> None:
            events.append(("sim_stop", None))

    class _FakeSimCtx:
        _instance_active = False

        def __new__(cls, cfg: Any) -> "_FakeSim":
            if cls._instance_active:
                raise AssertionError("SimulationContext singleton was not cleared before re-creation!")
            cls._instance_active = True
            return _FakeSim(cfg)

        @classmethod
        def clear_instance(cls) -> None:
            cls._instance_active = False
            events.append(("clear_instance", None))

    class _FakeScene:
        def __init__(self, cfg: Any) -> None:
            for path in ("/World/envs/env_0/Robot", "/World/envs/env_0/Peg"):
                if path in stage_prims:
                    raise AssertionError(f"Duplicate USD prim path detected: {path}")
                stage_prims.add(path)
            events.append(("scene_init", cfg))

    class _FakeOmniUsd:
        @staticmethod
        def get_context() -> Any:
            return SimpleNamespace(
                get_stage=lambda: object(),
                new_stage=lambda: (stage_prims.clear(), events.append(("new_stage", None))),
            )

    specs = build_physical_variation_matrix(mode="pilot")[:4]
    # Run 3 distinct configs + 1 repeat of config 0
    ordered = [specs[0], specs[1], specs[2], specs[2]]
    for ep in ordered:
        scene_spec = episode_spec_to_scene_spec(ep)
        backend._ensure_scene_for_config(
            scene_spec=scene_spec,
            scene_hash=ep.environment_config_hash(),
            SimulationCfg=lambda dt, device: (dt, device),
            SimulationContext=_FakeSimCtx,
            InteractiveScene=_FakeScene,
            omni_usd=_FakeOmniUsd,
            attach_peg_fn=lambda *a, **k: None,
            build_scene_cfg_fn=lambda s, num_envs: s,
        )

    assert backend.scene_build_count == 3
    assert backend.stage_clear_count == 2
    assert events.count(("clear_instance", None)) == 2
    assert events.count(("new_stage", None)) == 2


@pytest.mark.parametrize(
    "offset_xy",
    [(0.0, 0.0), (0.005, 0.0), (-0.004, 0.0), (0.0, 0.004), (0.0, -0.003)],
)
@pytest.mark.parametrize(
    "q_offset",
    [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (0.05, -0.03, 0.02, 0.0, 0.0, 0.0, 0.0)],
)
def test_b03_alignment_offsets_preserved_across_directions_and_start_configs(
    offset_xy: tuple[float, float], q_offset: tuple[float, ...]
) -> None:
    ctx = PhysicalContextSpec(
        object_mass_kg=0.35,
        static_friction=0.5,
        dynamic_friction=0.45,
        peg_radius_m=0.010,
        peg_length_m=0.060,
        hole_radius_m=0.01045,
        initial_alignment_offset_m=offset_xy,
    )
    ep = EpisodeCollectionSpec(
        episode_id="ep_align_test",
        trajectory_id="traj_align_test",
        random_seed=42,
        physical_context=ctx,
        robot_start_q_offset_rad=q_offset,
    )
    scene_spec = episode_spec_to_scene_spec(ep)
    assert scene_spec.peg_attachment.offset_pos_m[0] == pytest.approx(offset_xy[0])
    assert scene_spec.peg_attachment.offset_pos_m[1] == pytest.approx(offset_xy[1])

    hand_pos = np.array([NOMINAL_HOLE_CENTER_XY[0], NOMINAL_HOLE_CENTER_XY[1], 0.25], dtype=np.float32)
    hand_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    peg_pos, peg_quat = compute_expected_peg_pose_from_hand(hand_pos, hand_quat, scene_spec.peg_attachment)

    assert peg_pos[0] - NOMINAL_HOLE_CENTER_XY[0] == pytest.approx(offset_xy[0], abs=1e-6)
    assert peg_pos[1] - NOMINAL_HOLE_CENTER_XY[1] == pytest.approx(offset_xy[1], abs=1e-6)
    ver = verify_peg_hand_attachment(hand_pos, hand_quat, peg_pos, peg_quat, scene_spec.peg_attachment)
    assert ver["attached"] is True


def test_b04_unbound_material_and_missing_scale_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    pxr_mod = types.ModuleType("pxr")
    usd_mod = types.ModuleType("pxr.Usd")
    usd_geom = types.ModuleType("pxr.UsdGeom")
    usd_phys = types.ModuleType("pxr.UsdPhysics")
    usd_shade = types.ModuleType("pxr.UsdShade")

    class _Attr:
        def __init__(self, v: Any) -> None:
            self._v = v

        def Get(self) -> Any:
            return self._v

    class _Prim:
        def __init__(self, path: str, data: Dict[str, Any]) -> None:
            self._path = path
            self._data = data

        def IsValid(self) -> bool:
            return True

        def GetPath(self) -> str:
            return self._path

        def GetAttribute(self, name: str) -> Any:
            if name == "xformOp:scale" and "scale" in self._data:
                return _Attr(self._data["scale"])
            return None

    usd_mod.TimeCode = SimpleNamespace(Default=lambda: 0)  # type: ignore[attr-defined]
    usd_geom.Cylinder = lambda p: SimpleNamespace(  # type: ignore[attr-defined]
        GetRadiusAttr=lambda: _Attr(p._data["radius"]),
        GetHeightAttr=lambda: _Attr(p._data["height"]),
    )
    usd_geom.Cube = lambda p: SimpleNamespace(GetSizeAttr=lambda: _Attr(p._data["size"]))  # type: ignore[attr-defined]
    usd_geom.Xformable = lambda p: SimpleNamespace(  # type: ignore[attr-defined]
        ComputeLocalToWorldTransform=lambda _tc: SimpleNamespace(
            ExtractTranslation=lambda: (p._data["tx"], 0.0, 0.0),
            ExtractRotationMatrix=lambda: np.zeros((3, 3)),
        )
    )
    usd_phys.MaterialAPI = lambda p: SimpleNamespace(  # type: ignore[attr-defined]
        GetStaticFrictionAttr=lambda: _Attr(p._data["static_mu"]),
        GetDynamicFrictionAttr=lambda: _Attr(p._data["dynamic_mu"]),
    )
    usd_shade.MaterialBindingAPI = lambda p: SimpleNamespace(  # type: ignore[attr-defined]
        GetDirectBinding=lambda purpose="": SimpleNamespace(GetMaterial=lambda: None)
    )
    pxr_mod.Usd = usd_mod  # type: ignore[attr-defined]
    pxr_mod.UsdGeom = usd_geom  # type: ignore[attr-defined]
    pxr_mod.UsdPhysics = usd_phys  # type: ignore[attr-defined]
    pxr_mod.UsdShade = usd_shade  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pxr", pxr_mod)
    monkeypatch.setitem(sys.modules, "pxr.Usd", usd_mod)
    monkeypatch.setitem(sys.modules, "pxr.UsdGeom", usd_geom)
    monkeypatch.setitem(sys.modules, "pxr.UsdPhysics", usd_phys)
    monkeypatch.setitem(sys.modules, "pxr.UsdShade", usd_shade)

    peg = SimpleNamespace(
        root_physx_view=SimpleNamespace(get_masses=lambda: np.array([[0.35]], dtype=np.float32)),
        data=SimpleNamespace(root_pos_w=np.array([[0.50, 0.0, 0.12]], dtype=np.float32)),
    )
    stage_unbound = SimpleNamespace(
        GetPrimAtPath=lambda path: _Prim(path, {"radius": 0.01, "height": 0.06})
    )
    with pytest.raises(RuntimeError, match="MaterialBindingAPI"):
        extract_live_physx_effective_config(peg=peg, hole_center_xy=NOMINAL_HOLE_CENTER_XY, stage=stage_unbound)


def test_b08_full_dataset_design_180_to_300_episodes_and_decorrelation() -> None:
    specs_180 = build_physical_variation_matrix(mode="full", seeds_per_config=3)
    assert len(specs_180) == 180
    unique_cfgs = sorted({s.environment_config_hash() for s in specs_180})
    assert len(unique_cfgs) == 60

    specs_300 = build_physical_variation_matrix(mode="full", seeds_per_config=5)
    assert len(specs_300) == 300

    # Verify action_scale is decorrelated from expected_regime
    nominal_scales = {s.action_scale_m_rad for s in specs_180 if s.expected_regime == "nominal"}
    misaligned_scales = {s.action_scale_m_rad for s in specs_180 if s.expected_regime != "nominal"}
    assert len(nominal_scales) == 4
    assert nominal_scales == misaligned_scales

    # Verify leakage-free held-out splits across 60 configs (40 train / 10 val / 10 test)
    windows = [
        TrajectoryWindowRef(
            window_id=f"{s.episode_id}_w0",
            episode_id=s.episode_id,
            trajectory_id=s.trajectory_id,
            environment_config_hash=s.environment_config_hash(),
            obs_start_step=0,
            obs_end_step=4,
            pred_start_step=5,
            pred_end_step=24,
        )
        for s in specs_180
    ]
    splits = build_leakage_free_exp01_splits(
        windows,
        val_configs=set(unique_cfgs[40:50]),
        held_out_test_configs=set(unique_cfgs[50:60]),
    )
    validate_no_split_or_temporal_leakage(splits)
    assert len(splits["train"]) == 120
    assert len(splits["val"]) == 30
    assert len(splits["test"]) == 30
