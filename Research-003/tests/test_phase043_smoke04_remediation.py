"""Regression tests for EXP-001 smoke-04 exception preservation, PhysX extraction, and bounded shutdown."""

from __future__ import annotations

import json
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import modal_sim_app  # noqa: E402
import run_phase043_collection as col_runner  # noqa: E402
from probe1_3d.franka_peginhole_controller import NOMINAL_HOLE_CENTER_XY  # noqa: E402
from probe1_3d.trajectory_collector import (  # noqa: E402
    IsaacLabEpisodeBackend,
    build_physical_variation_matrix,
    collect_franka_peginhole_trajectories,
    extract_live_physx_effective_config,
)


def _install_pxr_stubs(monkeypatch: pytest.MonkeyPatch) -> type:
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
        def __init__(self, path: str, data: Dict[str, Any], children: List[_Prim] | None = None) -> None:
            self._path = path
            self._data = data
            self._children = list(children or [])

        def IsValid(self) -> bool:
            return True

        def GetPath(self) -> str:
            return self._path

        def GetChildren(self) -> List[_Prim]:
            return list(self._children)

        def GetAttribute(self, name: str) -> Any:
            if name == "xformOp:scale" and "scale" in self._data:
                return _Attr(self._data["scale"])
            return None

    usd_mod.TimeCode = SimpleNamespace(Default=lambda: 0)  # type: ignore[attr-defined]
    usd_geom.Cylinder = lambda prim: SimpleNamespace(  # type: ignore[attr-defined]
        GetRadiusAttr=lambda: _Attr(prim._data.get("radius")),
        GetHeightAttr=lambda: _Attr(prim._data.get("height")),
    )
    usd_geom.Cube = lambda prim: SimpleNamespace(  # type: ignore[attr-defined]
        GetSizeAttr=lambda: _Attr(prim._data.get("size")),
    )
    usd_geom.Xformable = lambda prim: SimpleNamespace(  # type: ignore[attr-defined]
        ComputeLocalToWorldTransform=lambda _tc: SimpleNamespace(
            ExtractTranslation=lambda: (prim._data["tx"], 0.0, 0.0),
            ExtractRotationMatrix=lambda: np.eye(3),
        )
    )
    usd_phys.MaterialAPI = lambda prim: SimpleNamespace(  # type: ignore[attr-defined]
        GetStaticFrictionAttr=lambda: _Attr(prim._data.get("static_mu")),
        GetDynamicFrictionAttr=lambda: _Attr(prim._data.get("dynamic_mu")),
    )
    usd_shade.MaterialBindingAPI = lambda prim: SimpleNamespace(  # type: ignore[attr-defined]
        GetDirectBinding=lambda purpose="": SimpleNamespace(
            GetMaterial=lambda: (
                SimpleNamespace(GetPrim=lambda: prim._data.get("bound_mat"))
                if prim._data.get("bound_mat") and purpose in ("physics", "")
                else None
            )
        )
    )

    pxr_mod.Usd = usd_mod  # type: ignore[attr-defined]
    pxr_mod.UsdGeom = usd_geom  # type: ignore[attr-defined]
    pxr_mod.UsdPhysics = usd_phys  # type: ignore[attr-defined]
    pxr_mod.UsdShade = usd_shade  # type: ignore[attr-defined]
    for name, mod in (
        ("pxr", pxr_mod),
        ("pxr.Usd", usd_mod),
        ("pxr.UsdGeom", usd_geom),
        ("pxr.UsdPhysics", usd_phys),
        ("pxr.UsdShade", usd_shade),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return _Prim


def test_physx_config_available_including_nested_isaaclab_prims(monkeypatch: pytest.MonkeyPatch) -> None:
    _Prim = _install_pxr_stubs(monkeypatch)
    mat_prim = _Prim("/World/envs/env_0/Peg/physicsMaterial", {"static_mu": 0.50, "dynamic_mu": 0.45})
    peg_mesh = _Prim(
        "/World/envs/env_0/Peg/geometry/mesh",
        {"radius": 0.010, "height": 0.060, "bound_mat": mat_prim},
    )
    peg_geom = _Prim("/World/envs/env_0/Peg/geometry", {}, children=[peg_mesh])
    peg_xform = _Prim("/World/envs/env_0/Peg", {}, children=[peg_geom])

    wall_px_mesh = _Prim(
        "/World/envs/env_0/HoleFixture/wall_pos_x/geometry/mesh",
        {"size": 1.0, "scale": (0.04955, 0.12, 0.035), "tx": 0.535225},
    )
    wall_nx_mesh = _Prim(
        "/World/envs/env_0/HoleFixture/wall_neg_x/geometry/mesh",
        {"size": 1.0, "scale": (0.04955, 0.12, 0.035), "tx": 0.464775},
    )
    prims = {
        "/World/envs/env_0/Peg": peg_xform,
        "/World/envs/env_0/HoleFixture/wall_pos_x": _Prim(
            "/World/envs/env_0/HoleFixture/wall_pos_x", {}, children=[wall_px_mesh]
        ),
        "/World/envs/env_0/HoleFixture/wall_neg_x": _Prim(
            "/World/envs/env_0/HoleFixture/wall_neg_x", {}, children=[wall_nx_mesh]
        ),
    }
    stage = SimpleNamespace(GetPrimAtPath=lambda p: prims.get(p))
    peg = SimpleNamespace(
        is_initialized=True,
        root_physx_view=SimpleNamespace(get_masses=lambda: np.array([[0.350]], dtype=np.float32)),
        data=SimpleNamespace(root_pos_w=np.array([[0.504, 0.0, 0.120]], dtype=np.float32)),
    )

    eff = extract_live_physx_effective_config(peg=peg, hole_center_xy=NOMINAL_HOLE_CENTER_XY, stage=stage)
    assert eff["object_mass_kg"] == pytest.approx(0.350)
    assert eff["static_friction"] == pytest.approx(0.50)
    assert eff["dynamic_friction"] == pytest.approx(0.45)
    assert eff["peg_radius_m"] == pytest.approx(0.010)
    assert eff["peg_length_m"] == pytest.approx(0.060)
    assert eff["hole_radius_m"] == pytest.approx(0.01045, abs=1e-5)
    assert eff["measurement_source"] == "live_physx_and_usd_ground_truth"
    assert eff["robot_observable"] is False
    assert eff["availability"]["object_mass_kg"]["available"] is True
    assert eff["availability"]["static_friction"]["prim_path"] == "/World/envs/env_0/Peg/geometry/mesh"


def test_physx_config_unavailable_properties_and_uninitialized_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    _Prim = _install_pxr_stubs(monkeypatch)

    # Uninitialized peg object
    with pytest.raises(RuntimeError, match="not initialized"):
        extract_live_physx_effective_config(
            peg=SimpleNamespace(is_initialized=False),
            hole_center_xy=NOMINAL_HOLE_CENTER_XY,
            stage=object(),
        )

    # Uninitialized PhysX view
    with pytest.raises(RuntimeError, match="root_physx_view"):
        extract_live_physx_effective_config(
            peg=SimpleNamespace(is_initialized=True, root_physx_view=None),
            hole_center_xy=NOMINAL_HOLE_CENTER_XY,
            stage=object(),
        )

    # Unavailable mass (None)
    with pytest.raises(RuntimeError, match="returned None"):
        extract_live_physx_effective_config(
            peg=SimpleNamespace(
                is_initialized=True,
                root_physx_view=SimpleNamespace(get_masses=lambda: None),
            ),
            hole_center_xy=NOMINAL_HOLE_CENTER_XY,
            stage=object(),
        )

    # Missing USD peg prim
    stage_missing = SimpleNamespace(GetPrimAtPath=lambda _p: None)
    peg_ok = SimpleNamespace(
        is_initialized=True,
        root_physx_view=SimpleNamespace(get_masses=lambda: np.array([[0.35]], dtype=np.float32)),
        data=SimpleNamespace(root_pos_w=np.array([[0.50, 0.0, 0.12]], dtype=np.float32)),
    )
    with pytest.raises(RuntimeError, match="peg prim not found"):
        extract_live_physx_effective_config(peg=peg_ok, hole_center_xy=NOMINAL_HOLE_CENTER_XY, stage=stage_missing)

    # Unavailable friction on bound material
    bad_mat = _Prim("/World/envs/env_0/Peg/physicsMaterial", {"static_mu": None, "dynamic_mu": 0.4})
    stage_bad_fric = SimpleNamespace(
        GetPrimAtPath=lambda p: _Prim(p, {"radius": 0.01, "height": 0.06, "bound_mat": bad_mat})
        if p == "/World/envs/env_0/Peg"
        else None
    )
    with pytest.raises(RuntimeError, match="static/dynamic friction unavailable"):
        extract_live_physx_effective_config(peg=peg_ok, hole_center_xy=NOMINAL_HOLE_CENTER_XY, stage=stage_bad_fric)


def test_extraction_exception_preserved_when_shutdown_fails_and_no_dataset_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    specs = build_physical_variation_matrix(mode="pilot")[:1]

    class _FailingBackend:
        def run_episode(self, _ep_spec: Any, _scene_spec: Any) -> Dict[str, Any]:
            raise RuntimeError("physx_config_extract boom: missing radius")

        def close(self) -> None:
            raise OSError("sim_app.close() crashed during cleanup")

    with pytest.raises(RuntimeError, match="physx_config_extract boom"):
        collect_franka_peginhole_trajectories(
            specs,
            output_dir=tmp_path,
            execute_live=True,
            nvidia_eula_accepted=True,
            sim_backend=_FailingBackend(),
        )

    captured = capsys.readouterr()
    assert "[HOROS][SHUTDOWN_ERROR]" in captured.err
    assert "sim_app.close() crashed during cleanup" in captured.err
    assert not (tmp_path / "collection_manifest.json").exists()
    assert not list((tmp_path / "episodes").glob("*.h5"))


def test_bounded_shutdown_timeout_records_status_and_forces_exit() -> None:
    stages: List[str] = []
    backend = IsaacLabEpisodeBackend(progress_cb=lambda s, _e, _d: stages.append(s))
    release_close = threading.Event()

    class _HangingApp:
        def close(self) -> None:
            release_close.wait(timeout=2.0)

    backend._simulation_app = _HangingApp()
    exit_codes: List[int] = []
    try:
        status = backend.close(
            timeout_seconds=0.05,
            force_exit_on_timeout=True,
            exit_code=1,
            exit_fn=lambda code: exit_codes.append(code),
        )
    finally:
        release_close.set()

    assert exit_codes == [1]
    assert status["shutdown_timed_out"] is True
    assert status["shutdown_forced_exit"] is True
    assert "timed out" in str(status["shutdown_error"])
    assert "simulation_shutdown_timeout" in stages


def test_original_traceback_survives_supervisor_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = col_runner.CollectionProgressTracker(job_id="smoke-tb-test", output_dir=tmp_path)
    tracker.record("simulation_reset", "ep_pilot_0000", {"success": True})
    tracker.record(
        "physx_config_extract_failed",
        "ep_pilot_0000",
        {
            "duration_ms": 0.298,
            "success": False,
            "failed_at_stage": "physx_config_extract_failed",
            "exception_type": "RuntimeError",
            "error": "RuntimeError: missing Cylinder radius",
            "traceback": "Traceback (most recent call last):\n  File x.py, line 1\nRuntimeError: missing Cylinder radius",
        },
    )

    import subprocess

    class _HangingProc:
        pid = 99999

        def wait(self, timeout: float | None = None) -> int:
            raise subprocess.TimeoutExpired(cmd=["python"], timeout=timeout or 1.0)

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _HangingProc())
    monkeypatch.setattr(modal_sim_app, "_terminate_process_tree", lambda *_a, **_kw: None)

    res = modal_sim_app._run_collection_subprocess_with_streaming_logs(
        cmd=["python", "-c", "pass"],
        run_cwd=str(tmp_path),
        sub_env={},
        output_dir=tmp_path,
        job_id="smoke-tb-test",
        subprocess_timeout=0.05,
    )
    assert res["timed_out"] is True
    assert res["returncode"] == 124

    prog = json.loads((tmp_path / "collection_progress.json").read_text(encoding="utf-8"))
    assert prog["current_stage"] == "timeout_interrupted"
    assert prog["timeout_stage"] == "physx_config_extract_failed"
    assert prog["exception_type"] == "RuntimeError"
    assert prog["last_error"] == "RuntimeError: missing Cylinder radius"
    assert "Traceback (most recent call last)" in prog["traceback"]
    assert prog["failed_at_stage"] == "physx_config_extract_failed"
    assert prog["last_successful_stage"] == "simulation_reset"
    assert prog["duration_ms"] == pytest.approx(0.298)

    sup = json.loads((tmp_path / "collection_supervisor_report.json").read_text(encoding="utf-8"))
    assert sup["exception_type"] == "RuntimeError"
    assert sup["last_error"] == "RuntimeError: missing Cylinder radius"
    assert sup["last_successful_stage"] == "simulation_reset"
