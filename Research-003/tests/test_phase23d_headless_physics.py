"""Phase 2.3D regression tests: headless physics-only AppLauncher & render=False stepping.

Pure CPU tests with mocked simulator objects — NEVER represent live Isaac Sim qualification.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FrankaPegInHoleController,
)
from probe1_world_model.phase21_episode_collector import (
    PINNED_PHYSICS_ONLY_EXPERIENCE,
    IsaacLabFrankaBackend,
    build_physics_only_launcher_config,
)
from probe1_world_model.phase23_live_qualification import run_live_qualification


class _FakeApp:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _RenderRecordingCtx:
    def __init__(self, *, fail_on_step: int | None = None) -> None:
        self.render_flags: List[bool] = []
        self.stopped = False
        self.fail_on_step = fail_on_step

    def reset(self) -> None:
        pass

    def step(self, render: bool = True) -> None:
        if self.fail_on_step is not None and len(self.render_flags) == self.fail_on_step:
            raise RuntimeError("injected physics step failure")
        self.render_flags.append(render)

    def stop(self) -> None:
        self.stopped = True


class _FakeScene:
    def write_data_to_sim(self) -> None:
        pass

    def update(self, dt: float) -> None:
        pass


class _FakeFranka:
    def __init__(self, joint_count: int = 7) -> None:
        self.joint_names = [f"panda_joint{i + 1}" for i in range(joint_count)]
        self.data = SimpleNamespace(
            joint_pos=FRANKA_HOME_Q_RAD.astype(np.float64).copy(),
            joint_vel=np.zeros(7, dtype=np.float64),
            applied_torque=None,
            computed_torque=None,
        )

    def set_joint_position_target(self, target: List[float]) -> None:
        pass


def test_physics_only_launcher_config_matches_phase03g_phase043() -> None:
    cfg = build_physics_only_launcher_config(headless=True, enable_cameras=False)
    assert cfg["launcher_class"] == "isaaclab.app.AppLauncher"
    assert cfg["experience"] == PINNED_PHYSICS_ONLY_EXPERIENCE
    assert cfg["render_on_step"] is False
    assert cfg["kwargs"]["headless"] is True
    assert cfg["kwargs"]["enable_cameras"] is False
    assert cfg["kwargs"]["experience"].endswith(PINNED_PHYSICS_ONLY_EXPERIENCE)
    assert cfg["env_overrides"] == {
        "ENABLE_CAMERAS": "0",
        "XR": "0",
        "LIVESTREAM": "0",
    }


def test_camera_enabled_launcher_config_preserves_cameras() -> None:
    cfg = build_physics_only_launcher_config(headless=True, enable_cameras=True)
    assert cfg["kwargs"]["enable_cameras"] is True
    assert cfg["render_on_step"] is True
    assert cfg["env_overrides"] == {}
    assert "experience" not in cfg["kwargs"]


def test_neutral_physics_qualification_passes_render_false_on_all_25_substeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_controller(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Controller must NOT be invoked in neutral physics-only qualification.")

    monkeypatch.setattr(FrankaPegInHoleController, "compute_step", _forbid_controller, raising=False)

    holder: Dict[str, Any] = {}

    def _create(_spec: Any) -> Dict[str, Any]:
        app = _FakeApp()
        ctx = _RenderRecordingCtx()
        holder.update({"app": app, "ctx": ctx})
        return {"sim_app": app, "sim_ctx": ctx, "scene": _FakeScene(), "franka": _FakeFranka()}

    backend = IsaacLabFrankaBackend(
        headless=True,
        enable_cameras=False,
        call_sim_ctx_stop=True,
        runtime_hooks={"create_runtime": _create},
    )
    res = run_live_qualification(
        owner_approved=True,
        eula_accepted=True,
        smoke_control_steps=5,
        runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY", "blockers": []},
        backend=backend,
        output_dir=None,
    )
    assert res["status"] == "QUALIFIED"
    assert res["task_controller_invoked"] is False
    assert res["persistent_volume_written"] is False
    assert res["live_episode_collected"] is False
    assert res["training_occurred"] is False
    assert res["physics_substeps_executed"] == 25
    assert holder["ctx"].render_flags == [False] * 25
    assert res["startup_info"]["launcher_config"]["experience"] == PINNED_PHYSICS_ONLY_EXPERIENCE
    assert holder["ctx"].stopped is True
    assert holder["app"].closed is True


def test_cleanup_on_init_failure_and_step_failure() -> None:
    holder: Dict[str, Any] = {}

    def _create_bad_joints(_spec: Any) -> Dict[str, Any]:
        app = _FakeApp()
        ctx = _RenderRecordingCtx()
        holder.update({"app": app, "ctx": ctx})
        return {"sim_app": app, "sim_ctx": ctx, "scene": _FakeScene(), "franka": _FakeFranka(joint_count=4)}

    backend_bad = IsaacLabFrankaBackend(headless=True, call_sim_ctx_stop=True, runtime_hooks={"create_runtime": _create_bad_joints})
    with pytest.raises(RuntimeError, match="requires >= 7 joints"):
        backend_bad.run_neutral_physics_qualification(control_intervals=5, substeps_per_interval=5)
    assert holder["ctx"].stopped is True
    assert holder["app"].closed is True

    holder2: Dict[str, Any] = {}

    def _create_step_fail(_spec: Any) -> Dict[str, Any]:
        app = _FakeApp()
        ctx = _RenderRecordingCtx(fail_on_step=2)
        holder2.update({"app": app, "ctx": ctx})
        return {"sim_app": app, "sim_ctx": ctx, "scene": _FakeScene(), "franka": _FakeFranka()}

    backend_fail = IsaacLabFrankaBackend(headless=True, call_sim_ctx_stop=True, runtime_hooks={"create_runtime": _create_step_fail})
    with pytest.raises(RuntimeError, match="injected physics step failure"):
        backend_fail.run_neutral_physics_qualification(control_intervals=5, substeps_per_interval=5)
    assert holder2["ctx"].stopped is True
    assert holder2["app"].closed is True
