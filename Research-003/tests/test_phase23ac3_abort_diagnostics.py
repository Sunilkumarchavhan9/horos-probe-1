"""Regression tests for Phase 2.3AC.3 abort-frame diagnostics and v2.0 offline rollout."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)
from probe1_3d.franka_peginhole_controller_v2 import FrankaPegInHoleControllerV2
from probe1_world_model.phase23p_single_episode_collector import (
    ARM_B_MANIFEST_SHA256,
    DEFAULT_ARM_B_MANIFEST_PATH,
    run_single_diagnostic_episode,
)


class _AbortAtStepBackend:
    def __init__(self, abort_step: int = 3) -> None:
        self._abort_step = abort_step

    def start(self):
        return {"scene_spec_present": True, "joint_names": [f"panda_joint{i}" for i in range(1, 8)]}

    def reset_episode(self, ep_spec: dict):
        return {"reset_ok": True, "initial_q_rad": [float(x) for x in FRANKA_HOME_Q_RAD], "initial_dq_rad_s": [0.0] * 7}

    def step_control(self, step_idx: int, substeps: int) -> dict[str, Any]:
        q = [float(x) for x in FRANKA_HOME_Q_RAD]
        if step_idx == self._abort_step:
            q[3] = float(FRANKA_JOINT_LOWER_RAD[3]) - 0.0025
        return {
            "timestamp_ns": (step_idx + 1) * 10_000_000,
            "simulation_step": (step_idx + 1) * substeps,
            "control_step_idx": step_idx,
            "controller_invocation_count": step_idx + 1,
            "task_stage": "approach",
            "operational_mode": 0,
            "q_rad": q,
            "dq_rad_s": [0.01] * 7,
            "q_target_rad": [float(x) for x in FRANKA_HOME_Q_RAD],
            "applied_torque_nm": [0.1] * 7,
            "computed_torque_nm": [0.1] * 7,
            "contact_force_n": [0.0, 0.0, 0.0],
            "wrench_6d": None,
            "peg_tip_position_m": [0.34, 0.0, 0.20],
            "peg_tip_velocity_m_s": [0.0, 0.0, 0.0],
            "hole_relative_position_m": [-0.15, 0.01, 0.165],
            "collision_violation": False,
            "torque_limit_violation": False,
            "availability": {
                "applied_torque_nm": "AVAILABLE",
                "computed_torque_nm": "AVAILABLE",
                "contact_force_n": "AVAILABLE",
                "wrench_6d": "UNAVAILABLE",
            },
        }

    def shutdown(self):
        return {"shutdown_ok": True, "shutdown_timed_out": False, "errors": []}


def test_abort_frame_snapshot_records_exact_offending_joint_and_blocks_persistence() -> None:
    res = run_single_diagnostic_episode(
        episode_id="p16_nominal_approach_v2_00",
        controller_version="probe1_controller_v2",
        arm_b_manifest_path=DEFAULT_ARM_B_MANIFEST_PATH,
        expected_arm_b_manifest_sha256=ARM_B_MANIFEST_SHA256,
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=False,
        backend=_AbortAtStepBackend(abort_step=3),
    )
    assert res["status"] == "ABORTED_JOINT_LIMIT_VIOLATION"
    assert res["persisted"] is False
    snap = res["abort_frame_snapshot"]
    assert snap is not None
    assert snap["step_idx"] == 3
    assert len(snap["offending_position_joints"]) == 1
    off = snap["offending_position_joints"][0]
    assert off["joint"] == "panda_joint4"
    assert off["side"] == "LOWER"
    assert off["margin_rad"] < 0.0
    assert math.isclose(off["margin_rad"], -0.0025, abs_tol=1e-6)


def test_offline_fk_ik_rollout_v2_gain_zero_stays_inside_joint_limits() -> None:
    ctrl = FrankaPegInHoleControllerV2(nullspace_posture_gain=0.0)
    ctrl.reset(seed=3402027)
    q = FRANKA_HOME_Q_RAD.copy()
    hole_xyz = (0.4926, -0.01173, 0.035)
    tip_prev, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
    for s in range(200):
        tip, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
        vel = (tip - tip_prev) / 0.01 if s > 0 else np.zeros(3, dtype=np.float32)
        res = ctrl.compute_safe_action(
            step_idx=s, num_steps=400, q_curr=q, hole_center_xyz=hole_xyz,
            contact_force_n=np.zeros(3, dtype=np.float32), dt_s=0.01,
            peg_tip_pos_m=tip, peg_tip_velocity_m_s=vel,
        )
        assert not res.rejected
        q = res.q_target.copy()
        assert bool(np.all(q >= FRANKA_JOINT_LOWER_RAD))
        assert bool(np.all(q <= FRANKA_JOINT_UPPER_RAD))
        tip_prev = tip
