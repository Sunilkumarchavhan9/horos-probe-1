"""Phase 2.3I regression tests: arm hold-target tensor, joint_ids & complete bounded shutdown."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any, List, Optional

import numpy as np
import pytest
torch = pytest.importorskip("torch")

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FrankaPegInHoleController,
)
from probe1_world_model.phase21_episode_collector import (
    FRANKA_ARM_JOINT_NAMES,
    IsaacLabFrankaBackend,
    build_arm_hold_target_tensor,
    resolve_franka_arm_joint_ids,
)


class _RecordingFranka:
    def __init__(self, joint_names: Optional[List[str]] = None) -> None:
        self.joint_names = joint_names or list(FRANKA_ARM_JOINT_NAMES) + [
            "panda_finger_joint1",
            "panda_finger_joint2",
        ]
        q_full = np.zeros(len(self.joint_names), dtype=np.float32)
        q_full[:7] = FRANKA_HOME_Q_RAD.astype(np.float32)
        self.data = SimpleNamespace(
            joint_pos=torch.tensor(q_full, dtype=torch.float32).unsqueeze(0),
            joint_vel=torch.zeros((1, len(self.joint_names)), dtype=torch.float32),
            applied_torque=None,
            computed_torque=None,
        )
        self.calls: List[tuple[Any, Any]] = []

    def set_joint_position_target(self, target: Any, joint_ids: Any = None) -> None:
        self.calls.append((target, joint_ids))


class _FakeScene:
    def write_data_to_sim(self) -> None:
        pass

    def update(self, dt: float) -> None:
        pass


def test_resolve_franka_arm_joint_ids_excludes_fingers_and_rejects_bad_names() -> None:
    names = ["panda_finger_joint1", *FRANKA_ARM_JOINT_NAMES, "panda_finger_joint2"]
    assert resolve_franka_arm_joint_ids(names) == [1, 2, 3, 4, 5, 6, 7]

    with pytest.raises(ValueError, match="panda_joint7"):
        resolve_franka_arm_joint_ids(list(FRANKA_ARM_JOINT_NAMES[:6]))


def test_hold_target_tensor_matches_device_dtype_shape_and_excludes_fingers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_ctrl(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Controller must not be called.")

    monkeypatch.setattr(FrankaPegInHoleController, "compute_step", _forbid_ctrl, raising=False)

    franka = _RecordingFranka()
    ctx = SimpleNamespace(reset=lambda: None, step=lambda render=False: None, stop=lambda: None)
    app = SimpleNamespace(close=lambda: None)
    backend = IsaacLabFrankaBackend(
        headless=True,
        runtime_hooks={
            "create_runtime": lambda _s: {
                "sim_app": app,
                "sim_ctx": ctx,
                "scene": _FakeScene(),
                "franka": franka,
            }
        },
    )
    qual = backend.run_neutral_physics_qualification(control_intervals=5, substeps_per_interval=5)
    assert qual["physics_substeps_executed"] == 25
    assert qual["arm_joint_ids"] == [0, 1, 2, 3, 4, 5, 6]
    assert len(franka.calls) == 25
    tgt, jids = franka.calls[0]
    assert isinstance(tgt, torch.Tensor)
    assert tuple(tgt.shape) == (1, 7)
    assert tgt.device == franka.data.joint_pos.device
    assert tgt.dtype == franka.data.joint_pos.dtype
    assert jids == [0, 1, 2, 3, 4, 5, 6]

    with pytest.raises(ValueError, match="exactly 7 finite values"):
        build_arm_hold_target_tensor([0.0] * 6, franka.data.joint_pos)


def test_complete_bounded_shutdown_runs_stop_and_close_off_main_thread() -> None:
    threads: List[str] = []
    main_name = threading.current_thread().name

    ctx = SimpleNamespace(
        reset=lambda: None,
        step=lambda render=False: None,
        stop=lambda: threads.append(f"stop:{threading.current_thread().name}"),
    )
    app = SimpleNamespace(close=lambda: threads.append(f"close:{threading.current_thread().name}"))
    b = IsaacLabFrankaBackend(
        headless=True,
        call_sim_ctx_stop=True,
        runtime_hooks={
            "create_runtime": lambda _s: {
                "sim_app": app,
                "sim_ctx": ctx,
                "scene": _FakeScene(),
                "franka": _RecordingFranka(),
            }
        },
    )
    b.start()
    sd = b.shutdown()
    assert sd["shutdown_ok"] is True
    assert sd["shutdown_timed_out"] is False
    assert sd["stop_duration_seconds"] is not None
    assert sd["close_duration_seconds"] is not None
    assert len(threads) == 2
    assert main_name not in threads[0] and main_name not in threads[1]


def test_stop_timeout_is_bounded_and_original_exception_is_preserved(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _hang_stop() -> None:
        time.sleep(2.0)

    def _boom_step(render: bool = False) -> None:
        raise RuntimeError("primary_physics_boom")

    b = IsaacLabFrankaBackend(
        headless=True,
        shutdown_timeout_seconds=0.1,
        call_sim_ctx_stop=True,
        runtime_hooks={
            "create_runtime": lambda _s: {
                "sim_app": SimpleNamespace(close=lambda: None),
                "sim_ctx": SimpleNamespace(reset=lambda: None, step=_boom_step, stop=_hang_stop),
                "scene": _FakeScene(),
                "franka": _RecordingFranka(),
            }
        },
    )
    with pytest.raises(RuntimeError, match="primary_physics_boom"):
        b.run_neutral_physics_qualification(control_intervals=1, substeps_per_interval=1)
    err = capsys.readouterr().err
    assert "[HOROS_ERROR]" in err
    assert "primary_physics_boom" in err
    assert '"stage":"shutdown_stop_start"' in err
