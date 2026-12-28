"""Phase 2.3N integration tests: real FrankaPegInHoleController.compute_action() wiring.

Pure CPU tests with mocked simulator objects — NEVER represent live Isaac Sim execution.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, List, Tuple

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
)


class _MockFranka:
    def __init__(self) -> None:
        self.joint_names = list(FRANKA_ARM_JOINT_NAMES) + ["panda_finger_joint1", "panda_finger_joint2"]
        q_full = np.zeros(9, dtype=np.float32)
        q_full[:7] = FRANKA_HOME_Q_RAD.astype(np.float32)
        self.data = SimpleNamespace(
            joint_pos=torch.tensor(q_full, dtype=torch.float32).unsqueeze(0),
            joint_vel=torch.zeros((1, 9), dtype=torch.float32),
            applied_torque=None,
            computed_torque=None,
        )
        self.applied: List[Tuple[Any, Any]] = []

    def set_joint_position_target(self, target: Any, joint_ids: Any = None) -> None:
        self.applied.append((target, joint_ids))


class _MockPeg:
    def __init__(self) -> None:
        self.data = SimpleNamespace(
            root_pos_w=torch.tensor([[0.50, 0.0, 0.120]], dtype=torch.float32),
            root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
            root_lin_vel_w=torch.zeros((1, 3), dtype=torch.float32),
            root_ang_vel_w=torch.zeros((1, 3), dtype=torch.float32),
        )


class _MockContactSensor:
    def __init__(self) -> None:
        self.data = SimpleNamespace(force_matrix_w=np.zeros((1, 1, 4, 3), dtype=np.float32))


def _make_backend(peg: Any = None) -> tuple[IsaacLabFrankaBackend, _MockFranka]:
    franka = _MockFranka()
    ctx = SimpleNamespace(reset=lambda: None, step=lambda render=False: None, stop=lambda: None)
    scene = SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: None)
    app = SimpleNamespace(close=lambda: None)
    backend = IsaacLabFrankaBackend(
        headless=True,
        runtime_hooks={
            "create_runtime": lambda _s: {
                "sim_app": app,
                "sim_ctx": ctx,
                "scene": scene,
                "franka": franka,
                "peg": peg if peg is not None else _MockPeg(),
                "contact_sensor": _MockContactSensor(),
            }
        },
    )
    return backend, franka


def test_step_control_invokes_real_compute_action_and_applies_arm_tensor(
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend, franka = _make_backend()
    backend.start()
    backend.reset_episode(
        {
            "episode_id": "p16_nominal_approach_00",
            "seed": 3402026,
            "horizon_steps": 400,
            "hole_offset_xy_m": [-0.00359, 0.0144],
        }
    )
    frame = backend.step_control(0, 5)
    err = capsys.readouterr().err
    assert frame["controller_invocation_count"] == 1
    assert frame["arm_joint_ids"] == [0, 1, 2, 3, 4, 5, 6]
    assert len(franka.applied) == 5
    tgt, jids = franka.applied[0]
    assert isinstance(tgt, torch.Tensor)
    assert tuple(tgt.shape) == (1, 7)
    assert tgt.device == franka.data.joint_pos.device
    assert tgt.dtype == franka.data.joint_pos.dtype
    assert jids == [0, 1, 2, 3, 4, 5, 6]
    for marker in (
        "controller_observation_start",
        "controller_observation_done",
        "controller_compute_action_start",
        "controller_compute_action_done",
        "controller_action_validation_done",
        "controller_action_apply_done",
    ):
        assert f'"stage":"{marker}"' in err
    backend.shutdown()


def test_step_control_fails_closed_without_peg_tip_no_fallback() -> None:
    class _NoPeg:
        data = None

    backend, franka = _make_backend(peg=_NoPeg())
    backend.start()
    backend.reset_episode({"episode_id": "p16_nominal_approach_00", "seed": 3402026, "horizon_steps": 400})
    with pytest.raises(ValueError, match="rejected"):
        backend.step_control(0, 5)
    assert franka.applied == []
    backend.shutdown()


@pytest.mark.parametrize(
    "bad_action",
    [
        np.array([math.nan] * 7, dtype=np.float32),
        np.array([0.0] * 6, dtype=np.float32),
        np.array([9.9] + [0.0] * 6, dtype=np.float32),
    ],
)
def test_step_control_rejects_nan_bad_dim_and_out_of_limit_actions(
    monkeypatch: pytest.MonkeyPatch,
    bad_action: np.ndarray,
) -> None:
    monkeypatch.setattr(
        FrankaPegInHoleController,
        "compute_action",
        lambda self, **kw: (bad_action, "approach", 0),
    )
    backend, franka = _make_backend()
    backend.start()
    backend.reset_episode({"episode_id": "p16_nominal_approach_00", "seed": 3402026, "horizon_steps": 400})
    with pytest.raises(ValueError):
        backend.step_control(0, 5)
    assert franka.applied == []
    backend.shutdown()
