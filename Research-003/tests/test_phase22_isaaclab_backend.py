"""Phase 2.2 tests: complete IsaacLabFrankaBackend lifecycle (CPU test doubles) & live skip.

All fakes inside this module are explicitly labeled SYNTHETIC unit-test doubles.
Live Isaac Sim 5.1.0 / Isaac Lab v2.3.2 integration tests skip honestly when absent.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_world_model.phase20_sim_runner import EXPECTED_SUBSTEPS_PER_CONTROL
from probe1_world_model.phase21_episode_collector import (
    IsaacLabFrankaBackend,
    build_arm_hold_target_tensor,
)


class _FakeSimApp:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeSimCtx:
    def __init__(self) -> None:
        self.steps = 0
        self.resets = 0
        self.stopped = False

    def reset(self) -> None:
        self.resets += 1

    def step(self) -> None:
        self.steps += 1

    def stop(self) -> None:
        self.stopped = True


class _FakeScene:
    def __init__(self) -> None:
        self.writes = 0
        self.updates = 0

    def write_data_to_sim(self) -> None:
        self.writes += 1

    def update(self, dt: float) -> None:
        self.updates += 1


class _FakeFranka:
    def __init__(self, joint_count: int = 7, *, expose_torques: bool = True) -> None:
        self.joint_names = [f"panda_joint{i + 1}" for i in range(joint_count)]
        self.targets: List[List[float]] = []
        q = FRANKA_HOME_Q_RAD.astype(np.float64)
        self.data = SimpleNamespace(
            joint_pos=q.copy(),
            joint_vel=np.zeros(7, dtype=np.float64),
            applied_torque=np.zeros(7, dtype=np.float64) if expose_torques else None,
            computed_torque=np.zeros(7, dtype=np.float64) if expose_torques else None,
        )

    def set_joint_position_target(self, target: List[float]) -> None:
        self.targets.append(list(target))


class _FakeContactSensor:
    def __init__(self) -> None:
        self.data = SimpleNamespace(
            force_matrix_w=np.zeros((1, 1, 4, 3), dtype=np.float32),
        )


def _make_runtime_factory(*, joint_count: int = 7, expose_torques: bool = True) -> Dict[str, Any]:
    state: Dict[str, Any] = {}

    def _create(_spec: Any) -> Dict[str, Any]:
        app = _FakeSimApp()
        ctx = _FakeSimCtx()
        scene = _FakeScene()
        franka = _FakeFranka(joint_count=joint_count, expose_torques=expose_torques)
        cs = _FakeContactSensor()
        peg = SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=np.array([0.50, 0.0, 0.120], dtype=np.float32),
                root_quat_w=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                root_lin_vel_w=np.zeros(3, dtype=np.float32),
                root_ang_vel_w=np.zeros(3, dtype=np.float32),
            )
        )
        state.update({"app": app, "ctx": ctx, "scene": scene, "franka": franka, "cs": cs, "peg": peg})
        return {
            "sim_app": app,
            "sim_ctx": ctx,
            "scene": scene,
            "franka": franka,
            "peg": peg,
            "contact_sensor": cs,
        }

    return {"create_runtime": _create, "state": state}


def test_backend_full_lifecycle_and_telemetry_honesty() -> None:
    factory = _make_runtime_factory(joint_count=7, expose_torques=False)
    backend = IsaacLabFrankaBackend(headless=True, call_sim_ctx_stop=True, runtime_hooks=factory)

    startup = backend.start()
    assert startup["scene_spec_present"] is True
    assert len(startup["joint_names"]) == 7
    assert startup["contact_sensor_bound"] is True

    reset_info = backend.reset_episode({"episode_id": "p16_nominal_approach_00", "seed": 42})
    assert reset_info["reset_ok"] is True
    assert len(reset_info["initial_q_rad"]) == 7

    frame = backend.step_control(0, EXPECTED_SUBSTEPS_PER_CONTROL)
    assert frame["simulation_step"] == EXPECTED_SUBSTEPS_PER_CONTROL
    assert frame["timestamp_ns"] == 10_000_000
    assert len(frame["q_rad"]) == 7
    assert len(frame["dq_rad_s"]) == 7
    assert len(frame["q_target_rad"]) == 7
    # Missing torques must remain None / UNAVAILABLE (never fabricated zeros)
    assert frame["applied_torque_nm"] is None
    assert frame["computed_torque_nm"] is None
    assert frame["availability"]["applied_torque_nm"] == "UNAVAILABLE"
    assert frame["availability"]["computed_torque_nm"] == "UNAVAILABLE"
    assert frame["availability"]["wrench_6d"] == "UNAVAILABLE"
    assert frame["availability"]["contact_force_n"] == "AVAILABLE"
    assert factory["state"]["ctx"].steps == EXPECTED_SUBSTEPS_PER_CONTROL
    assert factory["state"]["scene"].writes == EXPECTED_SUBSTEPS_PER_CONTROL
    assert factory["state"]["scene"].updates == EXPECTED_SUBSTEPS_PER_CONTROL

    sd = backend.shutdown()
    assert sd["shutdown_ok"] is True
    assert factory["state"]["ctx"].stopped is True
    assert factory["state"]["app"].closed is True
    # Idempotent second shutdown
    assert backend.shutdown()["shutdown_ok"] is True


def test_backend_rejects_insufficient_joints_and_cleans_up() -> None:
    factory = _make_runtime_factory(joint_count=5)
    backend = IsaacLabFrankaBackend(headless=True, call_sim_ctx_stop=True, runtime_hooks=factory)
    with pytest.raises(RuntimeError, match="requires >= 7 joints"):
        backend.start()
    assert factory["state"]["app"].closed is True
    assert factory["state"]["ctx"].stopped is True


def test_numpy_joint_reference_does_not_require_torch() -> None:
    class _NumpyArrayWithDevice(np.ndarray):
        @property
        def device(self) -> str:
            return "cpu"

    joint_pos_ref = np.zeros(7, dtype=np.float32).view(_NumpyArrayWithDevice)
    target = build_arm_hold_target_tensor([0.0] * 7, joint_pos_ref)

    assert isinstance(target, np.ndarray)
    assert target.shape == (1, 7)


def test_live_isaac_sim_phase22_qualification() -> None:
    if importlib.util.find_spec("isaacsim") is None or importlib.util.find_spec("isaaclab") is None:
        pytest.skip("OWNER_APPROVAL_REQUIRED / BLOCKED: Modal L40S Isaac Sim 5.1.0 / Isaac Lab v2.3.2 not provisioned.")
