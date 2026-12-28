"""Phase 2.3R regression tests — deterministic 9-DoF Franka initial-state contract."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_world_model.phase23r_initial_state import (
    CANONICAL_ARM_JOINT_NAMES,
    CANONICAL_FINGER_JOINT_NAMES,
    INITIAL_STATE_CONTRACT_VERSION,
    InitialStateContract,
    InitialStateStrategy,
    apply_deterministic_initial_state,
    build_full_articulation_state,
    resolve_arm_and_finger_joint_ids,
    validate_initial_state_snapshot,
)

JOINT_NAMES_9DOF = list(CANONICAL_ARM_JOINT_NAMES) + list(CANONICAL_FINGER_JOINT_NAMES)


class _FakeFranka:
    def __init__(self, init_q: np.ndarray, init_dq: np.ndarray, *, corrupt_readback: bool = False) -> None:
        self.data = SimpleNamespace(joint_pos=init_q.copy(), joint_vel=init_dq.copy())
        self.corrupt_readback = corrupt_readback
        self.write_calls = 0

    def write_joint_state_to_sim(self, q: np.ndarray, dq: np.ndarray) -> None:
        self.write_calls += 1
        assert q.shape == (1, 9) and dq.shape == (1, 9)
        assert q.dtype == np.float32 and dq.dtype == np.float32
        if self.corrupt_readback:
            bad = dq.copy()
            bad[0, 4] = -3.2417
            self.data.joint_pos = q.copy()
            self.data.joint_vel = bad
        else:
            self.data.joint_pos = q.copy()
            self.data.joint_vel = dq.copy()


def test_resolve_arm_and_finger_joint_mapping() -> None:
    arm_ids, finger_ids = resolve_arm_and_finger_joint_ids(JOINT_NAMES_9DOF)
    assert arm_ids == [0, 1, 2, 3, 4, 5, 6]
    assert finger_ids == [7, 8]

    reordered = list(CANONICAL_FINGER_JOINT_NAMES) + list(CANONICAL_ARM_JOINT_NAMES)
    arm_ids2, finger_ids2 = resolve_arm_and_finger_joint_ids(reordered)
    assert arm_ids2 == [2, 3, 4, 5, 6, 7, 8]
    assert finger_ids2 == [0, 1]

    with pytest.raises(ValueError):
        resolve_arm_and_finger_joint_ids(["panda_joint1", "panda_joint2"])


def test_build_full_articulation_state_shape_dtype_and_values() -> None:
    q_full, dq_full, arm_ids, finger_ids = build_full_articulation_state(
        joint_names=JOINT_NAMES_9DOF,
        arm_q_rad=tuple(float(x) for x in FRANKA_HOME_Q_RAD.tolist()),
        arm_dq_rad_s=(0.0,) * 7,
    )
    assert q_full.shape == (1, 9)
    assert dq_full.shape == (1, 9)
    assert q_full.dtype == np.float32
    assert dq_full.dtype == np.float32
    assert np.allclose(q_full[0, arm_ids], FRANKA_HOME_Q_RAD)
    assert np.allclose(q_full[0, finger_ids], [0.04, 0.04])
    assert np.all(dq_full == 0.0)


def test_phase23o_spawn_state_fails_joint_and_velocity_limit_validation() -> None:
    res = validate_initial_state_snapshot(
        q_rad=[0.000765, -0.005239, 0.000913, -0.010631, -0.012685, 0.010228, 0.010451],
        dq_rad_s=[-0.017371, -1.100286, 0.043140, -2.112543, -3.241682, 1.673161, 2.605877],
        contract=InitialStateContract(strategy=InitialStateStrategy.PRESERVE_SPAWN),
    )
    assert res["valid"] is False
    assert res["position_within_limits"] is False
    assert res["velocity_within_limits"] is False
    assert res["schema_version"] == INITIAL_STATE_CONTRACT_VERSION


def test_explicit_home_zero_vel_deterministic_apply_and_readback() -> None:
    franka = _FakeFranka(np.zeros((1, 9), dtype=np.float32), np.full((1, 9), -3.24, dtype=np.float32))
    contract = InitialStateContract(strategy=InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL)

    r1 = apply_deterministic_initial_state(franka=franka, joint_names=JOINT_NAMES_9DOF, contract=contract)
    r2 = apply_deterministic_initial_state(franka=franka, joint_names=JOINT_NAMES_9DOF, contract=contract)
    assert r1["applied"] is True and r2["applied"] is True
    assert r1["state_shape"] == [1, 9]
    assert r1["state_dtype"] == "float32"
    assert r1["validation"]["valid"] is True
    assert r1["validation"]["position_within_limits"] is True
    assert r1["validation"]["velocity_within_limits"] is True
    assert r1["validation"]["q_rad"] == r2["validation"]["q_rad"]
    assert r1["validation"]["dq_rad_s"] == [0.0] * 7
    assert franka.write_calls == 2


def test_mismatched_readback_and_missing_spec_fail_closed() -> None:
    franka_bad = _FakeFranka(
        np.zeros((1, 9), dtype=np.float32),
        np.zeros((1, 9), dtype=np.float32),
        corrupt_readback=True,
    )
    with pytest.raises(RuntimeError, match="readback failed"):
        apply_deterministic_initial_state(
            franka=franka_bad,
            joint_names=JOINT_NAMES_9DOF,
            contract=InitialStateContract(strategy=InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL),
        )

    with pytest.raises(ValueError, match="requires explicit arm_q_rad"):
        apply_deterministic_initial_state(
            franka=franka_bad,
            joint_names=JOINT_NAMES_9DOF,
            contract=InitialStateContract(
                strategy=InitialStateStrategy.CANONICAL_TASK_STATE,
                arm_q_rad=None,
                arm_dq_rad_s=None,
            ),
        )
