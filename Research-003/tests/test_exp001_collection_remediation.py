from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
SRC_DIR = REPO_ROOT / "Research-003" / "src"
for p in (SCRIPTS_DIR, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import modal_sim_app  # noqa: E402
import run_phase043_collection as col_runner  # noqa: E402
from probe1_3d.trajectory_collector import (  # noqa: E402
    IsaacLabEpisodeBackend,
    build_physical_variation_matrix,
    collect_franka_peginhole_trajectories,
)


def test_applauncher_initialized_before_simulator_imports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events: list[str] = []

    class _FakeApp:
        def close(self) -> None:
            events.append("app_close")

    class _FakeAppLauncher:
        def __init__(self, **kwargs: Any) -> None:
            # Verify isaacsim / isaaclab were NOT imported before AppLauncher was called
            assert "isaacsim" not in events
            assert "isaaclab" not in events
            events.append(f"AppLauncher:{kwargs.get('experience')}:{kwargs.get('enable_cameras')}")
            self.app = _FakeApp()

    # Remove any cached mock modules so we observe exact import order inside start()
    for m in ("isaacsim", "isaaclab", "isaaclab.app"):
        monkeypatch.delitem(sys.modules, m, raising=False)

    monkeypatch.setitem(sys.modules, "isaaclab.app", type("ILA", (), {"AppLauncher": _FakeAppLauncher}))

    def _make_mod(name: str) -> Any:
        events.append(name)
        return type(name, (), {"__version__": "5.1.0.0"})

    orig_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def _tracked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("isaacsim", "isaaclab") and "AppLauncher" not in "".join(events):
            raise AssertionError(f"Premature import of {name} before AppLauncher!")
        if name == "isaacsim":
            events.append("import_isaacsim")
            return type("IS", (), {"__version__": "5.1.0.0"})
        if name == "isaaclab":
            events.append("import_isaaclab")
            return type("IL", (), {"__version__": "0.54.2"})
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _tracked_import)

    stages: list[str] = []
    backend = IsaacLabEpisodeBackend(
        enable_cameras=False,
        progress_cb=lambda s, _e, _d: stages.append(s),
    )
    backend.start()
    assert events[0] == "AppLauncher:isaaclab.python.headless.kit:False"
    assert "import_isaacsim" in events and "import_isaaclab" in events
    assert stages == [
        "app_launcher_import",
        "app_launcher_start",
        "kit_ready",
        "simulator_imports_complete",
    ]


def test_failed_kit_startup_records_stage_and_never_writes_success_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "isaaclab.app",
        type("ILA", (), {"AppLauncher": lambda **_kw: (_ for _ in ()).throw(RuntimeError("kit failed to start"))}),
    )
    rc = col_runner.main(
        [
            "--job-id",
            "phase043-test-kit-fail",
            "--mode",
            "smoke",
            "--output-dir",
            str(tmp_path),
            "--physics-only",
            "--execute",
            "--accept-nvidia-eula",
            "--approve-existing-image-use",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "Sunil Kumar Chavhan",
            "--eula-accepted-at",
            "2026-12-17T18:51:02Z",
            "--eula-source",
            "founder_explicit_authorization",
        ]
    )
    assert rc == 1
    assert not (tmp_path / "collection_manifest.json").exists()
    prog = json.loads((tmp_path / "collection_progress.json").read_text(encoding="utf-8"))
    assert prog["current_stage"] == "failed"
    assert prog["details"]["failed_at_stage"] == "app_launcher_start"
    err_txt = capsys.readouterr().err
    assert "kit failed to start" in err_txt


def test_streaming_timeout_terminates_child_and_preserves_logs_and_commits_volume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real subprocess that prints a flushed marker, writes stderr, and sleeps until terminated
    script = tmp_path / "hang_child.py"
    script.write_text(
        "import sys, time\n"
        "print('[HOROS][STAGE] stage=physics_stepping', flush=True)\n"
        "print('stderr diagnostic line', file=sys.stderr, flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )

    res = modal_sim_app._run_collection_subprocess_with_streaming_logs(
        cmd=[sys.executable, "-u", str(script)],
        run_cwd=str(tmp_path),
        sub_env={"PYTHONUNBUFFERED": "1"},
        output_dir=tmp_path,
        job_id="phase043-timeout-test",
        subprocess_timeout=0.3,
    )
    assert res["timed_out"] is True
    assert res["returncode"] == 124
    assert "[HOROS][STAGE] stage=physics_stepping" in (tmp_path / "collection_child.stdout.log").read_text(encoding="utf-8")
    assert "stderr diagnostic line" in (tmp_path / "collection_child.stderr.log").read_text(encoding="utf-8")
    sup = json.loads((tmp_path / "collection_supervisor_report.json").read_text(encoding="utf-8"))
    assert sup["timed_out"] is True
    assert sup["episodes_collected"] == 0
    assert sup["collection_status"] == "INTERRUPTED"
    assert sup["dataset_valid"] is False

    # Verify Modal volume commit still runs on timeout inside _execute_remote_worker
    commits = {"sim": 0, "kit": 0}

    class _Vol:
        def __init__(self, key: str) -> None:
            self.key = key

        def commit(self) -> None:
            commits[self.key] += 1

    monkeypatch.setattr(
        modal_sim_app,
        "_run_collection_subprocess_with_streaming_logs",
        lambda **_kw: res,
    )
    worker_res = modal_sim_app._execute_remote_worker(
        job_id="phase043-timeout-test",
        job_kind="phase043_smoke_collection",
        isaaclab_repo="/opt/IsaacLab",
        output_dir=str(tmp_path),
        max_duration_seconds=900,
        accept_nvidia_eula=True,
        approve_remote_image_build=False,
        approve_existing_image_use=True,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver_identity="Sunil Kumar Chavhan",
        eula_accepted_at="2026-12-17T18:51:02Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="founder_explicit_authorization",
        sim_outputs_volume=_Vol("sim"),
        kit_cache_volume=_Vol("kit"),
    )
    assert commits["sim"] == 1
    assert commits["kit"] == 1
    assert worker_res["timed_out"] is True
    assert worker_res["returncode"] == 124
    assert worker_res["artifact_persistence"]["diagnostic_artifacts_persisted"] is True


def test_franka_reset_precedes_body_lookup_and_blocks_premature_access(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import numpy as np
    from probe1_3d.franka_peginhole_controller import episode_spec_to_scene_spec

    events: list[str] = []

    class _FakeTensor:
        def __init__(self, arr: Any) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)
            self.device = "cpu"
            self.dtype = np.float32

        def clone(self) -> "_FakeTensor":
            return _FakeTensor(self._arr.copy())

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def __getitem__(self, item: Any) -> "_FakeTensor":
            return _FakeTensor(self._arr[item])

        def __setitem__(self, item: Any, val: Any) -> None:
            self._arr[item] = val._arr if isinstance(val, _FakeTensor) else val

    class _FakeFranka:
        def __init__(self) -> None:
            self._reset_done = False
            self.is_initialized = False
            self.data = type(
                "D",
                (),
                {
                    "joint_pos": _FakeTensor(np.zeros((1, 9))),
                    "joint_vel": _FakeTensor(np.zeros((1, 9))),
                    "body_state_w": _FakeTensor(np.zeros((1, 11, 13))),
                },
            )()

        @property
        def body_names(self) -> list[str]:
            if not self._reset_done:
                raise AttributeError("'Articulation' object has no attribute '_root_physx_view'")
            return [f"link_{i}" for i in range(8)] + ["panda_hand", "panda_leftfinger", "panda_rightfinger"]

        def find_bodies(self, name: str) -> tuple[list[int], list[str]]:
            events.append(f"find_bodies:{name}")
            if not self._reset_done:
                raise AttributeError("'Articulation' object has no attribute '_root_physx_view'")
            idx = self.body_names.index(name)
            return ([idx], [name])

        def write_joint_state_to_sim(self, *_a: Any, **_kw: Any) -> None:
            pass

        def set_joint_position_target(self, *_a: Any, **_kw: Any) -> None:
            pass

    franka = _FakeFranka()

    class _FakeSim:
        def reset(self) -> None:
            events.append("sim.reset")
            franka._reset_done = True
            franka.is_initialized = True

        def step(self, render: bool = False) -> None:
            pass

        def stop(self) -> None:
            pass

    class _FakePeg:
        def __init__(self) -> None:
            self.data = type(
                "PD",
                (),
                {
                    "root_state_w": _FakeTensor(np.zeros((1, 13))),
                    "root_pos_w": _FakeTensor(np.zeros((1, 3))),
                    "root_quat_w": _FakeTensor(np.array([[1.0, 0.0, 0.0, 0.0]])),
                    "root_lin_vel_w": _FakeTensor(np.zeros((1, 3))),
                    "root_ang_vel_w": _FakeTensor(np.zeros((1, 3))),
                },
            )()

        def write_root_pose_to_sim(self, *_a: Any, **_kw: Any) -> None:
            pass

        def write_root_velocity_to_sim(self, *_a: Any, **_kw: Any) -> None:
            pass

    class _FakeContact:
        def __init__(self) -> None:
            self.data = type("CD", (), {"net_forces_w": _FakeTensor(np.zeros((1, 1, 3)))})()

    scene_map = {"robot": franka, "peg": _FakePeg(), "peg_contact_sensor": _FakeContact()}

    class _FakeScene:
        def __getitem__(self, key: str) -> Any:
            return scene_map[key]

        def write_data_to_sim(self) -> None:
            pass

        def update(self, dt: float = 0.0) -> None:
            pass

    fake_torch = type(
        "FakeTorch",
        (),
        {
            "manual_seed": staticmethod(lambda _s: None),
            "tensor": staticmethod(lambda a, **_kw: _FakeTensor(a)),
            "zeros_like": staticmethod(lambda t: _FakeTensor(np.zeros_like(t._arr))),
        },
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "isaacsim", type("IS", (), {"__version__": "5.1.0.0"}))
    monkeypatch.setitem(sys.modules, "isaaclab", type("IL", (), {"__version__": "0.54.2"}))
    monkeypatch.setitem(
        sys.modules,
        "isaaclab.app",
        type("ILA", (), {"AppLauncher": lambda **_kw: type("AL", (), {"app": type("A", (), {"close": lambda _s: None})()})()}),
    )
    monkeypatch.setitem(sys.modules, "isaaclab.scene", type("SC", (), {"InteractiveScene": lambda *_a, **_kw: _FakeScene()}))
    monkeypatch.setitem(
        sys.modules,
        "isaaclab.sim",
        type("SM", (), {"SimulationCfg": lambda **kw: kw, "SimulationContext": lambda _cfg: _FakeSim()}),
    )
    usd_mod = type("OU", (), {"get_context": staticmethod(lambda: type("C", (), {"get_stage": lambda _s: None})())})
    monkeypatch.setitem(sys.modules, "omni.usd", usd_mod)
    monkeypatch.setitem(sys.modules, "omni", type("O", (), {"usd": usd_mod}))

    import probe1_3d.isaac_live_scene as ils
    import probe1_3d.trajectory_collector as tc

    monkeypatch.setattr(ils, "attach_peg_to_hand_usd", lambda *_a, **_kw: None)
    monkeypatch.setattr(ils, "build_isaac_lab_interactive_scene_cfg", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        ils,
        "compute_expected_peg_pose_from_hand",
        lambda *_a, **_kw: (np.zeros(3, dtype=np.float32), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
    )
    monkeypatch.setattr(
        ils,
        "verify_peg_hand_attachment",
        lambda *_a, **_kw: {
            "attached": True,
            "peg_rel_hand_pos_m": [0.0, 0.0, 0.1334],
            "peg_rel_hand_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
    )
    monkeypatch.setattr(
        tc,
        "extract_live_physx_effective_config",
        lambda **_kw: {"peg_mass_kg": 0.25, "friction_coeff": 0.35, "alignment_offset_x_m": 0.0, "alignment_offset_y_m": 0.0},
    )

    ep_spec = build_physical_variation_matrix(mode="pilot")[0]
    scene_spec = episode_spec_to_scene_spec(ep_spec, enable_cameras=False)
    stages: list[str] = []
    backend = IsaacLabEpisodeBackend(enable_cameras=False, progress_cb=lambda s, _e, _d: stages.append(s))
    raw = backend.run_episode(ep_spec, scene_spec)
    assert events == ["sim.reset", "find_bodies:panda_hand"]
    assert stages.index("simulation_reset") < stages.index("franka_articulation_init")
    assert len(raw["steps"]) == ep_spec.num_steps

    # Failed sim.reset() must prevent body lookup
    events.clear()
    franka._reset_done = False

    class _FailingSim(_FakeSim):
        def reset(self) -> None:
            events.append("sim.reset_fail")
            raise RuntimeError("reset failed")

    backend._sim = _FailingSim()
    with pytest.raises(RuntimeError, match="reset failed"):
        backend.run_episode(ep_spec, scene_spec)
    assert events == ["sim.reset_fail"]

    # Failed body lookup produces explicit diagnostic report in run_phase043_collection
    class _MissingBodyFranka(_FakeFranka):
        def find_bodies(self, name: str) -> tuple[list[int], list[str]]:
            raise ValueError(f"Expected exactly 1 body named {name!r}, found 0")

    missing_franka = _MissingBodyFranka()
    missing_franka.is_initialized = True
    scene_map["robot"] = missing_franka
    backend._sim = _FakeSim()

    def _run_with_progress(*a: Any, **kw: Any) -> Any:
        backend._progress_cb = kw.get("progress_cb")
        return collect_franka_peginhole_trajectories(*a, sim_backend=backend, **kw)

    monkeypatch.setattr(col_runner, "collect_franka_peginhole_trajectories", _run_with_progress)
    rc = col_runner.main(
        [
            "--job-id",
            "phase043-body-fail",
            "--mode",
            "smoke",
            "--output-dir",
            str(tmp_path),
            "--physics-only",
            "--execute",
            "--accept-nvidia-eula",
            "--approve-existing-image-use",
            "--approve-gpu-provisioning",
            "--approve-paid-job-execution",
            "--approve-remote-artifact-write",
            "--approver",
            "Sunil Kumar Chavhan",
            "--eula-accepted-at",
            "2026-12-17T18:51:02Z",
            "--eula-source",
            "founder_explicit_authorization",
        ]
    )
    assert rc == 1
    prog = json.loads((tmp_path / "collection_progress.json").read_text(encoding="utf-8"))
    assert prog["current_stage"] == "failed"
    assert prog["details"]["failed_at_stage"] == "franka_body_lookup_failed"
