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
import run_phase03g_qualification as qual_runner  # noqa: E402
from probe1_3d.phase03g_qualification import (  # noqa: E402
    compute_artifact_sha256,
    write_detached_sha256_manifest,
)


def test_atomic_pre_close_persistence_preserves_original_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path = tmp_path / "phase03g_qualification_report.json"
    manifest_path = tmp_path / "phase03g_qualification_report.manifest.json"
    events: list[str] = []

    class _BoomApp:
        def close(self) -> None:
            events.append("close_called")
            assert report_path.exists()
            assert manifest_path.exists()
            raise RuntimeError("RigidObject.__del__ secondary cleanup error")

    def _fake_launch(**_kw: Any) -> _BoomApp:
        events.append("app_launched")
        return _BoomApp()

    monkeypatch.setattr(qual_runner, "_launch_isaaclab_app", _fake_launch)
    monkeypatch.setattr(
        qual_runner,
        "_query_nvidia_smi",
        lambda: {"gpu_name": "NVIDIA L40S", "driver_version": "620.70.10"},
    )
    monkeypatch.setattr(
        qual_runner,
        "_probe_container_graphics_environment",
        lambda _g: {"vulkan_probe_metadata": {"vulkan_initialized": True}},
    )

    # Inject fake torch / isaacsim / isaaclab / InteractiveScene failure
    fake_scene_mod = type(
        "FakeSceneMod",
        (),
        {"InteractiveScene": staticmethod(lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("scene prim missing")))},
    )
    fake_sim_mod = type(
        "FakeSimMod",
        (),
        {"SimulationCfg": lambda **kw: kw, "SimulationContext": lambda cfg: object()},
    )
    fake_torch = type(
        "FakeTorch",
        (),
        {"cuda": type("C", (), {"is_available": staticmethod(lambda: True), "get_device_name": staticmethod(lambda _i: "NVIDIA L40S")})},
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "isaacsim", type("IS", (), {"__version__": "5.1.0.0"}))
    monkeypatch.setitem(sys.modules, "isaaclab", type("IL", (), {"__version__": "0.54.2"}))
    monkeypatch.setitem(sys.modules, "isaaclab.scene", fake_scene_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", fake_sim_mod)
    monkeypatch.setattr(qual_runner, "build_isaac_lab_interactive_scene_cfg", lambda *_a, **_kw: {})
    monkeypatch.setattr(qual_runner, "ensure_hole_fixture_parent_prim", lambda *_a, **_kw: "/World/envs/env_0/HoleFixture")

    def _on_before_close(obs: Dict[str, Any]) -> None:
        events.append("on_before_close")
        qual_runner._atomic_write_text(report_path, json.dumps(obs, indent=2))
        write_detached_sha256_manifest(report_path, manifest_path)

    obs = qual_runner._collect_live_observations(
        tmp_path,
        physics_only=True,
        isaaclab_repo=tmp_path,
        on_before_close=_on_before_close,
    )
    assert events == ["app_launched", "on_before_close", "close_called"]
    assert obs["failing_stage"] == "interactive_scene_init"
    assert obs["failure_type"] == "ValueError"
    assert "scene prim missing" in str(obs["failure_reason"])
    assert "ValueError: scene prim missing" in str(obs["failure_traceback"])
    assert "RigidObject.__del__ secondary cleanup error" in str(obs["shutdown_error"])

    persisted = json.loads(report_path.read_text(encoding="utf-8"))
    assert persisted["failing_stage"] == "interactive_scene_init"
    assert "scene prim missing" in persisted["failure_reason"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["sha256"] == compute_artifact_sha256(report_path)


def test_physics_pass_manifest_naming_and_missing_report_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_path = tmp_path / "phase03g_qualification_report.json"
    manifest_path = tmp_path / "phase03g_qualification_report.manifest.json"
    report_path.write_text(json.dumps({"overall_status": "FAIL", "physics_only_status": "FAIL"}), encoding="utf-8")
    write_detached_sha256_manifest(report_path, manifest_path)

    class _FakeVol:
        def commit(self) -> None:
            return None

    import subprocess

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: type("P", (), {"returncode": 1, "stdout": "fail", "stderr": ""})(),
    )

    res = modal_sim_app._execute_remote_worker(
        job_id="phase03g-modal-phys-01",
        job_kind="physics_pass",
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
        sim_outputs_volume=_FakeVol(),
        kit_cache_volume=_FakeVol(),
    )
    assert res["artifact_persistence"]["persisted"] is True
    assert res["artifact_persistence"]["verification_status"] == "PASS"
    assert res["artifact_persistence"]["manifest_path"] == str(manifest_path)

    # Missing report fails closed
    report_path.unlink()
    res_missing = modal_sim_app._execute_remote_worker(
        job_id="phase03g-modal-phys-01",
        job_kind="physics_pass",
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
        sim_outputs_volume=_FakeVol(),
        kit_cache_volume=_FakeVol(),
    )
    assert res_missing["artifact_persistence"]["persisted"] is False
    assert res_missing["returncode"] == 1


def test_modal_function_registration_omits_deprecated_max_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: Dict[str, Any] = {}

    class _FakeImg:
        def env(self, *_a: Any, **_kw: Any) -> "_FakeImg":
            return self

        def add_local_dir(self, *_a: Any, **_kw: Any) -> "_FakeImg":
            return self

    class _FakeImageCls:
        @staticmethod
        def from_id(_id: str) -> _FakeImg:
            return _FakeImg()

    class _FakeVol:
        @staticmethod
        def from_name(*_a: Any, **_kw: Any) -> object:
            return object()

    class _FakeApp:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def function(
            self,
            *,
            image: Any = None,
            gpu: Any = None,
            memory: Any = None,
            timeout: Any = None,
            serialized: Any = None,
            volumes: Any = None,
            secrets: Any = None,
            min_containers: Any = None,
            max_containers: Any = None,
            buffer_containers: Any = None,
            retries: Any = None,
            single_use_containers: Any = None,
            startup_timeout: Any = None,
            max_inputs: Any = None,
        ):
            captured.update(
                {
                    "timeout": timeout,
                    "min_containers": min_containers,
                    "max_containers": max_containers,
                    "buffer_containers": buffer_containers,
                    "retries": retries,
                    "single_use_containers": single_use_containers,
                    "startup_timeout": startup_timeout,
                    "max_inputs": max_inputs,
                }
            )
            return lambda fn: fn

    fake_modal = type("FakeModal", (), {"Image": _FakeImageCls, "Volume": _FakeVol, "App": _FakeApp})()
    monkeypatch.setattr(modal_sim_app, "modal", fake_modal)
    modal_sim_app._create_modal_app_and_worker(
        timeout_seconds=900,
        job_kind="physics_pass",
        pinned_image_id="im-wL9XuJayzChwRHFFcTmd43",
    )
    assert captured["timeout"] == 900
    assert captured["startup_timeout"] == 300
    assert captured["min_containers"] == 0
    assert captured["max_containers"] == 1
    assert captured["buffer_containers"] == 0
    assert captured["retries"] == 0
    assert captured["single_use_containers"] is True
    assert captured["max_inputs"] is None


def test_hole_fixture_parent_prim_creation_and_wall_hierarchy(monkeypatch: pytest.MonkeyPatch) -> None:
    from probe1_3d.isaac_live_scene import (
        LivePegInHoleSceneSpec,
        ensure_hole_fixture_parent_prim,
        resolve_hole_fixture_parent_prim_path,
    )

    spec = LivePegInHoleSceneSpec(enable_cameras=False)
    assert resolve_hole_fixture_parent_prim_path(spec, env_index=0) == "/World/envs/env_0/HoleFixture"
    walls = spec.hole.wall_cuboids()
    assert sorted(walls.keys()) == ["wall_neg_x", "wall_neg_y", "wall_pos_x", "wall_pos_y"]
    for wall_name in walls:
        assert f"{spec.hole.prim_prefix}/{wall_name}".startswith("{ENV_REGEX_NS}/HoleFixture/wall_")

    defined_paths: list[str] = []
    valid_paths: set[str] = set()

    class _FakePrim:
        def __init__(self, valid: bool) -> None:
            self._valid = valid

        def IsValid(self) -> bool:
            return self._valid

    class _FakeStage:
        def GetPrimAtPath(self, path: str) -> _FakePrim:
            return _FakePrim(path in valid_paths)

    class _FakeXform:
        @staticmethod
        def Define(_stage: Any, path: str) -> None:
            defined_paths.append(path)
            valid_paths.add(path)

    fake_pxr = type("FakePxr", (), {"UsdGeom": type("UG", (), {"Xform": _FakeXform})})()
    monkeypatch.setitem(sys.modules, "pxr", fake_pxr)

    stage = _FakeStage()
    out_path = ensure_hole_fixture_parent_prim(spec, stage=stage, env_index=0)
    assert out_path == "/World/envs/env_0/HoleFixture"
    assert defined_paths == [
        "/World",
        "/World/envs",
        "/World/envs/env_0",
        "/World/envs/env_0/HoleFixture",
    ]
    # Idempotent second call must not recreate parent prims
    ensure_hole_fixture_parent_prim(spec, stage=stage, env_index=0)
    assert len(defined_paths) == 4


def test_isaaclab_and_isaacsim_version_reconciliation(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib import metadata as importlib_metadata
    from probe1_3d.modal_sim_infra import PINNED_ISAACLAB_COMMIT
    from probe1_3d.phase03g_qualification import (
        detect_isaacsim_version,
        evaluate_eleven_point_runtime_evidence,
    )

    # 1. Isaac Sim metadata fallback when __version__ is None
    monkeypatch.setattr(
        importlib_metadata,
        "version",
        lambda name: "5.1.0.0" if name == "isaacsim-core" else (_ for _ in ()).throw(importlib_metadata.PackageNotFoundError(name)),
    )
    assert detect_isaacsim_version(type("IS", (), {"__version__": None})()) == "5.1.0.0"

    # Unknown version returns None (not fabricated)
    monkeypatch.setattr(
        importlib_metadata,
        "version",
        lambda name: (_ for _ in ()).throw(importlib_metadata.PackageNotFoundError(name)),
    )
    assert detect_isaacsim_version(type("IS", (), {"__version__": None})()) is None

    # 2. Isaac Lab 0.54.2 accepted ONLY with pinned commit; rejected with wrong/missing commit
    checks_ok = evaluate_eleven_point_runtime_evidence(
        gpu_name="NVIDIA L40S",
        driver_version="620.70.10",
        cuda_available=True,
        vulkan_initialized=True,
        rtx_rendering_verified=None,
        isaacsim_version="5.1.0.0",
        isaaclab_version="0.54.2",
        isaaclab_git_commit=PINNED_ISAACLAB_COMMIT,
        franka_initialized=True,
        physics_stepped=True,
        gravity_drop_m=0.01,
        contact_force_finite=True,
        rgbd_frames_valid=None,
    )
    assert checks_ok["05_isaac_sim_startup"].status == "PASS"
    assert checks_ok["06_isaac_lab_compatibility"].status == "PASS"

    checks_bad_commit = evaluate_eleven_point_runtime_evidence(
        gpu_name="NVIDIA L40S",
        driver_version="620.70.10",
        cuda_available=True,
        vulkan_initialized=True,
        rtx_rendering_verified=None,
        isaacsim_version="5.1.0.0",
        isaaclab_version="0.54.2",
        isaaclab_git_commit="deadbeef",
        franka_initialized=True,
        physics_stepped=True,
        gravity_drop_m=0.01,
        contact_force_finite=True,
        rgbd_frames_valid=None,
    )
    assert checks_bad_commit["06_isaac_lab_compatibility"].status == "FAIL"

    checks_bad_ver = evaluate_eleven_point_runtime_evidence(
        gpu_name="NVIDIA L40S",
        driver_version="620.70.10",
        cuda_available=True,
        vulkan_initialized=True,
        rtx_rendering_verified=None,
        isaacsim_version=None,
        isaaclab_version="0.53.0",
        isaaclab_git_commit=PINNED_ISAACLAB_COMMIT,
        franka_initialized=True,
        physics_stepped=True,
        gravity_drop_m=0.01,
        contact_force_finite=True,
        rgbd_frames_valid=None,
    )
    assert checks_bad_ver["05_isaac_sim_startup"].status == "NOT_VERIFIED"
    assert checks_bad_ver["06_isaac_lab_compatibility"].status == "FAIL"


def test_bounded_shutdown_normal_exception_timeout_and_forced_exit() -> None:
    import threading
    import time

    # 1. Normal shutdown
    obs_ok: Dict[str, Any] = {"failure_reason": None, "shutdown_error": None}
    qual_runner.bounded_simulation_app_shutdown(
        type("AppOK", (), {"close": staticmethod(lambda: None)})(),
        obs=obs_ok,
        timeout_seconds=1.0,
    )
    assert obs_ok["shutdown_timed_out"] is False
    assert obs_ok["shutdown_forced_exit"] is False
    assert obs_ok["shutdown_error"] is None
    assert obs_ok["shutdown_duration_seconds"] >= 0.0

    # 2. Shutdown exception
    obs_err: Dict[str, Any] = {"failure_reason": None, "shutdown_error": None}
    qual_runner.bounded_simulation_app_shutdown(
        type("AppErr", (), {"close": staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("close boom")))})(),
        obs=obs_err,
        timeout_seconds=1.0,
    )
    assert obs_err["shutdown_timed_out"] is False
    assert "close boom" in str(obs_err["shutdown_error"])

    # 3. Shutdown timeout + forced exit fallback (passing vs failed qualification)
    gate_ev = threading.Event()

    def _hanging_close() -> None:
        gate_ev.wait(timeout=2.0)

    exit_codes: list[int] = []
    persisted_before_exit: list[bool] = []
    obs_hang_pass: Dict[str, Any] = {"failure_reason": None, "shutdown_error": None}
    qual_runner.bounded_simulation_app_shutdown(
        type("AppHang", (), {"close": staticmethod(_hanging_close)})(),
        obs=obs_hang_pass,
        timeout_seconds=0.05,
        on_before_forced_exit=lambda o: persisted_before_exit.append(bool(o["shutdown_timed_out"])),
        exit_fn=lambda c: exit_codes.append(c),
        exit_code_fn=lambda _o: 0,
    )
    assert obs_hang_pass["shutdown_timed_out"] is True
    assert obs_hang_pass["shutdown_forced_exit"] is True
    assert persisted_before_exit == [True]
    assert exit_codes == [0]

    # Failed qualification must still force exit non-zero (1)
    exit_codes_fail: list[int] = []
    obs_hang_fail: Dict[str, Any] = {"failure_reason": "physics failed", "shutdown_error": None}
    qual_runner.bounded_simulation_app_shutdown(
        type("AppHang2", (), {"close": staticmethod(_hanging_close)})(),
        obs=obs_hang_fail,
        timeout_seconds=0.05,
        exit_fn=lambda c: exit_codes_fail.append(c),
    )
    gate_ev.set()
    time.sleep(0.02)
    assert exit_codes_fail == [1]


def test_contact_sensor_four_explicit_wall_paths() -> None:
    from probe1_3d.isaac_live_scene import LivePegInHoleSceneSpec, build_contact_sensor_filter_paths

    spec = LivePegInHoleSceneSpec(enable_cameras=False)
    paths = build_contact_sensor_filter_paths(spec)
    assert paths == [
        "{ENV_REGEX_NS}/HoleFixture/wall_pos_x",
        "{ENV_REGEX_NS}/HoleFixture/wall_neg_x",
        "{ENV_REGEX_NS}/HoleFixture/wall_pos_y",
        "{ENV_REGEX_NS}/HoleFixture/wall_neg_y",
    ]
    assert len(paths) == 4


def test_collection_physics_only_command_and_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    cmd, report_name, env_overrides = modal_sim_app.build_modal_worker_command(
        job_id="phase043-modal-smoke-01",
        job_kind="phase043_smoke_collection",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="/vol/sim_outputs/datasets",
        approver_identity="Sunil Kumar Chavhan",
        eula_accepted_at="2026-12-17T18:51:02Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="founder_explicit_authorization",
    )
    assert "--physics-only" in cmd
    assert "--approve-existing-image-use" in cmd
    assert "--approve-remote-image-build" not in cmd
    assert report_name == "collection_manifest.json"
    assert env_overrides == {"ENABLE_CAMERAS": "0", "XR": "0", "LIVESTREAM": "0", "PYTHONUNBUFFERED": "1"}

    rc = modal_sim_app.main(
        [
            "--job-id",
            "phase043-modal-smoke-01",
            "--job-kind",
            "phase043_smoke_collection",
            "--pinned-image-id",
            "im-wL9XuJayzChwRHFFcTmd43",
            "--max-duration-seconds",
            "900",
            "--max-spend-usd",
            "5.0",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "DRY_RUN_ONLY"
    assert out["gpu_provisioned"] is False
    assert out["credits_spent"] == 0.0
    assert out["job_config"]["output_dir"] == "/vol/sim_outputs/datasets/phase043-modal-smoke-01"
    assert out["cost_and_timeout_limitations"]["image_reuse_status"]["pinned_image_id"] == "im-wL9XuJayzChwRHFFcTmd43"


def test_episode_outcome_classification_separates_success_failed_interrupted_invalid() -> None:
    import numpy as np
    from probe1_3d.experiment01_protocol import Experiment01StepRecord
    from probe1_3d.trajectory_collector import (
        Experiment01EpisodeBundle,
        build_physical_variation_matrix,
        classify_episode_outcome,
    )

    ctx = build_physical_variation_matrix(mode="pilot")[0].physical_context

    def _step(nan_pos: bool = False) -> Experiment01StepRecord:
        jp = np.zeros(7, dtype=np.float32)
        rec = Experiment01StepRecord(
            timestep=0,
            timestamp_s=0.01,
            joint_positions_rad=jp,
            joint_velocities_rad_s=np.zeros(7, dtype=np.float32),
            ee_pos_m=np.zeros(3, dtype=np.float32),
            ee_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            ee_vel_m_s=np.zeros(3, dtype=np.float32),
            obj_pos_m=np.zeros(3, dtype=np.float32),
            obj_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            obj_lin_vel_m_s=np.zeros(3, dtype=np.float32),
            obj_ang_vel_rad_s=np.zeros(3, dtype=np.float32),
            action_type="joint_position_target",
            action_values=np.zeros(7, dtype=np.float32),
            action_duration_s=0.01,
            control_hz=100.0,
            task_stage="approach",
            operational_mode=0,
            joint_efforts_nm=None,
            contact_net_force_n=np.zeros(3, dtype=np.float32),
            wrench_6d=None,
            tactile_forces=None,
            sensor_availability={"contact_sensor": "AVAILABLE"},
        )
        if nan_pos:
            rec.joint_positions_rad[0] = np.nan
        return rec

    def _bundle(steps: tuple[Experiment01StepRecord, ...], success: bool, term: str) -> Experiment01EpisodeBundle:
        return Experiment01EpisodeBundle(
            episode_id="ep_0",
            trajectory_id="tr_0",
            simulation_version="5.1.0",
            environment_config_hash="h0",
            random_seed=42,
            physical_context=ctx,
            steps=steps,
            termination_reason=term,
            success=success,
        )

    assert classify_episode_outcome(_bundle((_step(),), True, "peg_inserted")) == "SUCCESS"
    assert classify_episode_outcome(_bundle((_step(),), False, "max_steps_reached")) == "FAILED"
    assert classify_episode_outcome(_bundle((_step(),), True, "timeout_interrupted")) == "INTERRUPTED"
    assert classify_episode_outcome(_bundle((_step(nan_pos=True),), True, "peg_inserted")) == "INVALID"
    assert classify_episode_outcome(_bundle((), False, "empty")) == "INVALID"
