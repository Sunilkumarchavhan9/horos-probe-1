"""Phase 2.3G regression tests: HoleFixture parent prim creation before InteractiveScene.

Pure CPU tests — NEVER represent live USD-stage or Isaac Sim execution.
"""

from __future__ import annotations

import inspect
import sys
import types
from typing import Any, List

import pytest

from probe1_3d.isaac_live_scene import (
    LivePegInHoleSceneSpec,
    ensure_hole_fixture_parent_prim,
    resolve_hole_fixture_parent_prim_path,
)
from probe1_world_model.phase21_episode_collector import IsaacLabFrankaBackend


def test_hole_fixture_parent_prim_helper_called_before_interactive_scene() -> None:
    src = inspect.getsource(IsaacLabFrankaBackend._build_default_runtime_objects)
    assert "ensure_hole_fixture_parent_prim" in src
    idx_prim = src.index("ensure_hole_fixture_parent_prim(spec, env_index=0)")
    idx_scene = src.index("scene = InteractiveScene(scene_cfg)")
    assert idx_prim < idx_scene


def test_resolve_hole_fixture_parent_prim_path_env0() -> None:
    spec = LivePegInHoleSceneSpec(enable_cameras=False)
    assert resolve_hole_fixture_parent_prim_path(spec, env_index=0) == "/World/envs/env_0/HoleFixture"


def test_build_default_runtime_objects_orders_prim_before_scene_and_propagates_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: List[Any] = []

    class _FakeApp:
        def close(self) -> None:
            events.append("close")

    class _FakeAppLauncher:
        def __init__(self, **kwargs: Any) -> None:
            self.app = _FakeApp()
            events.append(("launcher", kwargs))

    class _FakeSimCtx:
        def __init__(self, cfg: Any) -> None:
            events.append("sim_ctx")

        def reset(self) -> None:
            events.append("sim_reset")

    class _FakeScene:
        def __init__(self, cfg: Any) -> None:
            events.append("interactive_scene")

        def __getitem__(self, key: str) -> Any:
            return object()

    def _fake_ensure(spec: Any, *, stage: Any = None, env_index: int = 0) -> str:
        events.append(("ensure_prim", spec.enable_cameras, env_index))
        return "/World/envs/env_0/HoleFixture"

    fake_isaaclab = types.ModuleType("isaaclab")
    fake_app_mod = types.ModuleType("isaaclab.app")
    fake_app_mod.AppLauncher = _FakeAppLauncher  # type: ignore[attr-defined]
    fake_sim_mod = types.ModuleType("isaaclab.sim")
    fake_sim_mod.SimulationCfg = lambda **kw: kw  # type: ignore[attr-defined]
    fake_sim_mod.SimulationContext = _FakeSimCtx  # type: ignore[attr-defined]
    fake_scene_mod = types.ModuleType("isaaclab.scene")
    fake_scene_mod.InteractiveScene = _FakeScene  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "isaaclab", fake_isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.app", fake_app_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", fake_sim_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.scene", fake_scene_mod)

    fake_omni = types.ModuleType("omni")
    fake_omni_usd = types.ModuleType("omni.usd")
    fake_omni_usd.get_context = lambda: types.SimpleNamespace(get_stage=lambda: object())  # type: ignore[attr-defined]
    fake_omni.usd = fake_omni_usd  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "omni", fake_omni)
    monkeypatch.setitem(sys.modules, "omni.usd", fake_omni_usd)

    import probe1_3d.isaac_live_scene as live_scene_mod
    import probe1_world_model.phase21_episode_collector as p21_mod

    monkeypatch.setattr(
        live_scene_mod,
        "build_isaac_lab_interactive_scene_cfg",
        lambda spec, *, num_envs=1: {"spec": spec, "num_envs": num_envs},
    )
    monkeypatch.setattr(live_scene_mod, "ensure_hole_fixture_parent_prim", _fake_ensure)
    monkeypatch.setattr(
        p21_mod,
        "attach_peg_to_hand_usd",
        lambda stage, **kw: (events.append("attach_peg"), "/World/envs/env_0/PegHandFixedJoint")[1],
    )

    backend = IsaacLabFrankaBackend(headless=True, enable_cameras=False)
    spec = LivePegInHoleSceneSpec(enable_cameras=False)
    backend._build_default_runtime_objects(spec)

    prim_idx = next(i for i, e in enumerate(events) if isinstance(e, tuple) and e[0] == "ensure_prim")
    scene_idx = events.index("interactive_scene")
    attach_idx = events.index("attach_peg")
    reset_idx = events.index("sim_reset")
    assert events[prim_idx] == ("ensure_prim", False, 0)
    assert prim_idx < scene_idx < attach_idx < reset_idx

    # Error propagation: InteractiveScene must NOT run if parent prim creation fails
    events.clear()

    def _fail_ensure(spec: Any, *, stage: Any = None, env_index: int = 0) -> str:
        events.append("ensure_prim_failed")
        raise RuntimeError("USD stage not ready")

    monkeypatch.setattr(live_scene_mod, "ensure_hole_fixture_parent_prim", _fail_ensure)
    with pytest.raises(RuntimeError, match="USD stage not ready"):
        backend._build_default_runtime_objects(spec)
    assert "interactive_scene" not in events


def test_ensure_hole_fixture_parent_prim_fails_without_stage() -> None:
    # Ensure calling with explicit missing stage fails closed rather than silently skipping
    spec = LivePegInHoleSceneSpec(enable_cameras=False)
    with pytest.raises((ImportError, RuntimeError)):
        ensure_hole_fixture_parent_prim(spec, stage=None, env_index=0)
