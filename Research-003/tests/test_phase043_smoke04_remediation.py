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
    usd_phys.FixedJoint = lambda prim: SimpleNamespace(  # type: ignore[attr-defined]
        GetLocalPos0Attr=lambda: _Attr(prim._data.get("local_pos0")),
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


def test_per_operation_watchdog_identifies_hanging_operation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from probe1_3d.trajectory_collector import _run_tracked_op

    tracker = col_runner.CollectionProgressTracker(job_id="watchdog-test", output_dir=tmp_path)
    gate = threading.Event()

    def _slow_op() -> str:
        gate.wait(timeout=0.25)
        return "done"

    res = _run_tracked_op(
        tracker.record,
        "final_step_sim_step",
        "ep_pilot_0000",
        _slow_op,
        watchdog_seconds=0.04,
    )
    assert res == "done"
    err = capsys.readouterr().err
    assert "[HOROS][OP_WATCHDOG]" in err
    assert "stage=final_step_sim_step" in err
    prog = json.loads((tmp_path / "collection_progress.json").read_text(encoding="utf-8"))
    assert prog["last_operation_entered"] == "final_step_sim_step"
    stages = [h["current_stage"] for h in prog["history"]]
    assert "final_step_sim_step_start" in stages
    assert "final_step_sim_step_watchdog_timeout" in stages
    assert "final_step_sim_step_complete" in stages


def test_post_loop_stage_markers_and_atomic_hdf5_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from probe1_3d.data_storage import MultimodalEpisodePayload, save_episode_hdf5

    # 1. Atomic HDF5 write cleans up temp file on error and leaves no partial .h5
    h5_target = tmp_path / "episodes" / "ep_test.h5"
    payload = MultimodalEpisodePayload(
        episode_id="ep_test",
        group_id="cfg0",
        seed=0,
        task="peg_in_hole",
        stratum="train",
        asset_revision="rev",
        simulator_version="sim",
        camera_calibration={"cameras_enabled": False},
        observables={"timestamps_s": np.array([0.1, 0.2], dtype=np.float64), "control_subactions": np.zeros((2, 1, 7), dtype=np.float32)},
        privileged_targets={"obj_pos_m": np.zeros((2, 3), dtype=np.float32)},
    )
    import probe1_3d.data_storage as ds

    def _boom_h5(*_a: Any, **_kw: Any) -> Any:
        raise OSError("disk full during hdf5 write")

    monkeypatch.setattr(ds.h5py, "File", _boom_h5)
    with pytest.raises(OSError, match="disk full"):
        save_episode_hdf5(h5_target, payload)
    assert not h5_target.exists()
    assert not list((tmp_path / "episodes").glob(".*tmp*"))

    # 2. Verify post-loop stage markers in collect_franka_peginhole_trajectories
    monkeypatch.undo()
    specs = build_physical_variation_matrix(mode="pilot")[:1]
    ep0 = specs[0]
    stages: List[str] = []
    tracker = col_runner.CollectionProgressTracker(job_id="postloop-test", output_dir=tmp_path)

    def _rec(s: str, e: str | None = None, d: Dict[str, Any] | None = None) -> None:
        stages.append(s)
        tracker.record(s, e, d)

    class _FakeBackend:
        def run_episode(self, ep_spec: Any, _scene_spec: Any) -> Dict[str, Any]:
            step_dt = 1.0 / float(ep_spec.control_hz)
            steps = []
            for i in range(ep_spec.num_steps):
                steps.append(
                    {
                        "timestep": i,
                        "timestamp_s": float((i + 1) * step_dt),
                        "joint_positions_rad": np.zeros(7, dtype=np.float32),
                        "joint_velocities_rad_s": np.zeros(7, dtype=np.float32),
                        "ee_pos_m": np.array([0.5, 0.0, 0.2], dtype=np.float32),
                        "ee_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                        "ee_vel_m_s": np.zeros(3, dtype=np.float32),
                        "obj_pos_m": np.array([0.5, 0.0, 0.1], dtype=np.float32),
                        "obj_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                        "obj_lin_vel_m_s": np.zeros(3, dtype=np.float32),
                        "obj_ang_vel_rad_s": np.zeros(3, dtype=np.float32),
                        "action_type": "joint_pos_target_rad",
                        "action_values": np.zeros(7, dtype=np.float32),
                        "task_stage": "approach",
                        "operational_mode": 0,
                        "contact_net_force_n": None,
                        "sensor_availability": {"contact_net_force_n": "UNAVAILABLE"},
                    }
                )
            return {
                "simulation_version": "isaacsim=5.1.0;isaaclab=2.3.2",
                "effective_config": {
                    "object_mass_kg": ep_spec.physical_context.object_mass_kg,
                    "static_friction": ep_spec.physical_context.static_friction,
                    "dynamic_friction": ep_spec.physical_context.dynamic_friction,
                    "peg_radius_m": ep_spec.physical_context.peg_radius_m,
                    "peg_length_m": ep_spec.physical_context.peg_length_m,
                    "hole_radius_m": ep_spec.physical_context.hole_radius_m,
                    "initial_alignment_offset_m": ep_spec.physical_context.initial_alignment_offset_m,
                },
                "steps": steps,
                "success": True,
                "termination_reason": "inserted",
                "failure_category": None,
                "recovery_outcome": None,
            }

        def close(self) -> Dict[str, Any]:
            return {"shutdown_timed_out": False, "shutdown_forced_exit": False, "shutdown_error": None}

    res = collect_franka_peginhole_trajectories(
        [ep0],
        output_dir=tmp_path,
        execute_live=True,
        nvidia_eula_accepted=True,
        sim_backend=_FakeBackend(),
        progress_cb=_rec,
    )
    assert Path(res["manifest_path"]).exists()
    for expected in (
        "verify_effective_config_start",
        "verify_effective_config_complete",
        "hdf5_serialization_start",
        "hdf5_serialization_complete",
        "episode_validation_start",
        "episode_validation_complete",
        "manifest_creation_start",
        "manifest_creation_complete",
        "artifact_persistence",
    ):
        assert expected in stages


@pytest.mark.parametrize("expected_offset", [(0.0, 0.0), (0.004, -0.001)])
def test_alignment_provenance_uses_fixed_joint_despite_franka_home_pose(
    monkeypatch: pytest.MonkeyPatch, expected_offset: tuple[float, float]
) -> None:
    from probe1_3d.experiment01_protocol import PhysicalContextSpec
    from probe1_3d.franka_peginhole_controller import verify_effective_simulator_config

    _Prim = _install_pxr_stubs(monkeypatch)
    mat_prim = _Prim("/World/envs/env_0/Peg/physicsMaterial", {"static_mu": 0.50, "dynamic_mu": 0.45})
    joint_prim = _Prim(
        "/World/envs/env_0/PegHandFixedJoint",
        {"local_pos0": (expected_offset[0], expected_offset[1], 0.1334)},
    )
    prims = {
        "/World/envs/env_0/PegHandFixedJoint": joint_prim,
        "/World/envs/env_0/Peg": _Prim(
            "/World/envs/env_0/Peg", {"radius": 0.010, "height": 0.060, "bound_mat": mat_prim}
        ),
        "/World/envs/env_0/HoleFixture/wall_pos_x": _Prim(
            "/World/envs/env_0/HoleFixture/wall_pos_x",
            {"size": 1.0, "scale": (0.04955, 0.12, 0.035), "tx": 0.535225},
        ),
        "/World/envs/env_0/HoleFixture/wall_neg_x": _Prim(
            "/World/envs/env_0/HoleFixture/wall_neg_x",
            {"size": 1.0, "scale": (0.04955, 0.12, 0.035), "tx": 0.464775},
        ),
    }
    stage = SimpleNamespace(GetPrimAtPath=lambda p: prims.get(p))
    # Peg is currently at Franka home pose (x=0.339m -> -0.161m from hole_center_x=0.50m)
    peg = SimpleNamespace(
        is_initialized=True,
        root_physx_view=SimpleNamespace(get_masses=lambda: np.array([[0.350]], dtype=np.float32)),
        data=SimpleNamespace(root_pos_w=np.array([[0.339, -0.00013, 0.250]], dtype=np.float32)),
    )

    eff = extract_live_physx_effective_config(peg=peg, hole_center_xy=NOMINAL_HOLE_CENTER_XY, stage=stage)
    assert eff["initial_alignment_offset_m"] == pytest.approx(expected_offset, abs=1e-6)
    assert eff["availability"]["initial_alignment_offset_m"]["source"] == "usd_physics.FixedJoint.localPos0"

    ctx_match = PhysicalContextSpec(
        object_mass_kg=0.350,
        static_friction=0.50,
        dynamic_friction=0.45,
        peg_radius_m=0.010,
        peg_length_m=0.060,
        hole_radius_m=0.01045,
        initial_alignment_offset_m=expected_offset,
    )
    ver = verify_effective_simulator_config(ctx_match, eff)
    assert ver["verified"] is True

    # Genuine alignment mismatch must still fail closed
    ctx_mismatch = PhysicalContextSpec(
        object_mass_kg=0.350,
        static_friction=0.50,
        dynamic_friction=0.45,
        peg_radius_m=0.010,
        peg_length_m=0.060,
        hole_radius_m=0.01045,
        initial_alignment_offset_m=(0.009, 0.0),
    )
    with pytest.raises(ValueError, match="initial_alignment_offset_m"):
        verify_effective_simulator_config(ctx_mismatch, eff)


def test_hanging_sim_stop_is_bounded_by_shutdown_worker() -> None:
    stages: List[str] = []
    backend = IsaacLabEpisodeBackend(progress_cb=lambda s, _e, _d: stages.append(s))
    release_stop = threading.Event()

    class _HangingSim:
        def stop(self) -> None:
            release_stop.wait(timeout=2.0)

    class _FastApp:
        def close(self) -> None:
            return None

    backend._sim = _HangingSim()
    backend._simulation_app = _FastApp()
    exit_codes: List[int] = []
    try:
        status = backend.close(
            timeout_seconds=0.05,
            force_exit_on_timeout=True,
            exit_code=1,
            exit_fn=lambda code: exit_codes.append(code),
        )
    finally:
        release_stop.set()

    assert exit_codes == [1]
    assert status["shutdown_timed_out"] is True
    assert status["shutdown_forced_exit"] is True
    assert "timed out" in str(status["shutdown_error"])
    assert "simulation_shutdown_timeout" in stages
