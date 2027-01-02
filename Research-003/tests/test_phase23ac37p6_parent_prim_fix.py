"""AC.37P6 Fixture Repair — Offline tests for parent Xform init & 4-wall prim resolution."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Dict

import pytest

from probe1_3d.isaac_live_scene import (
    LivePegInHoleSceneSpec,
    build_contact_sensor_filter_paths,
    ensure_hole_fixture_parent_prim,
    resolve_hole_fixture_parent_prim_path,
)


class _FakePrim:
    def __init__(self, path: str) -> None:
        self.path = path

    def IsValid(self) -> bool:
        return True


class _FakeStage:
    def __init__(self) -> None:
        self.prims: Dict[str, _FakePrim] = {}

    def GetPrimAtPath(self, path: str):
        return self.prims.get(path)


def test_parent_prim_path_uses_exact_env_namespace() -> None:
    spec = LivePegInHoleSceneSpec()
    assert resolve_hole_fixture_parent_prim_path(spec, env_index=0) == "/World/envs/env_0/HoleFixture"
    assert resolve_hole_fixture_parent_prim_path(spec, env_index=2) == "/World/envs/env_2/HoleFixture"


def test_ensure_hole_fixture_parent_prim_defines_full_hierarchy(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = _FakeStage()
    defined_order = []

    fake_pxr = types.ModuleType("pxr")

    class _FakeXform:
        @staticmethod
        def Define(st: _FakeStage, path: str) -> _FakePrim:
            defined_order.append(path)
            p = _FakePrim(path)
            st.prims[path] = p
            return p

    fake_pxr.UsdGeom = types.SimpleNamespace(Xform=_FakeXform)
    monkeypatch.setitem(sys.modules, "pxr", fake_pxr)

    spec = LivePegInHoleSceneSpec()
    parent = ensure_hole_fixture_parent_prim(spec, stage=stage, env_index=0)
    assert parent == "/World/envs/env_0/HoleFixture"
    assert defined_order == [
        "/World",
        "/World/envs",
        "/World/envs/env_0",
        "/World/envs/env_0/HoleFixture",
    ]
    assert stage.GetPrimAtPath(parent).IsValid() is True


def test_missing_stage_fails_closed() -> None:
    fake_omni = types.ModuleType("omni")
    fake_usd = types.ModuleType("omni.usd")
    fake_usd.get_context = lambda: types.SimpleNamespace(get_stage=lambda: None)
    fake_omni.usd = fake_usd
    old_omni = sys.modules.get("omni")
    old_usd = sys.modules.get("omni.usd")
    sys.modules["omni"] = fake_omni
    sys.modules["omni.usd"] = fake_usd
    try:
        with pytest.raises(RuntimeError, match="USD stage is not initialized"):
            ensure_hole_fixture_parent_prim(LivePegInHoleSceneSpec(), stage=None, env_index=0)
    finally:
        if old_omni is None:
            sys.modules.pop("omni", None)
        else:
            sys.modules["omni"] = old_omni
        if old_usd is None:
            sys.modules.pop("omni.usd", None)
        else:
            sys.modules["omni.usd"] = old_usd


def test_all_four_wall_filter_paths_match_parent_and_order() -> None:
    spec = LivePegInHoleSceneSpec()
    parent = resolve_hole_fixture_parent_prim_path(spec, env_index=0)
    paths = [p.replace("{ENV_REGEX_NS}", "/World/envs/env_0") for p in build_contact_sensor_filter_paths(spec)]
    assert paths == [
        f"{parent}/wall_pos_x",
        f"{parent}/wall_neg_x",
        f"{parent}/wall_pos_y",
        f"{parent}/wall_neg_y",
    ]
