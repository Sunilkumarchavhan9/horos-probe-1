"""Regression tests for Phase 2.3X one-action repaired-scene controller smoke test."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import numpy as np

from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_3d.isaac_live_scene import (
    LivePegInHoleSceneSpec,
    compute_expected_peg_pose_from_hand,
    resolve_hole_geometry,
)
from probe1_3d.modal_sim_infra import ModalJobConfig, plan_or_validate_modal_job
from probe1_world_model.phase23r_initial_state import (
    CANONICAL_ARM_JOINT_NAMES,
    CANONICAL_FINGER_JOINT_NAMES,
)
from probe1_world_model.phase23x_one_action_smoke_test import run_one_action_repaired_smoke_test

JOINT_NAMES = list(CANONICAL_ARM_JOINT_NAMES + CANONICAL_FINGER_JOINT_NAMES)
RT_READY = {"runtime_verdict": "SIMULATOR_RUNTIME_READY"}


def _load_modal_sim_app():
    app_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_sim_app.py"
    spec = importlib.util.spec_from_file_location("modal_sim_app_p23x", app_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class _FakeRepairedBackend:
    def __init__(
        self,
        *,
        invocations: int = 1,
        substeps: int = 5,
        q_target: Optional[List[float]] = None,
        dq_post: Optional[List[float]] = None,
        torque_violation: bool = False,
        collision_violation: bool = False,
        reject_controller: bool = False,
        drift_post_action: bool = False,
        flip_peg_post_action: bool = False,
        hole_override_xy: Optional[tuple[float, float]] = None,
        shutdown_timed_out: bool = False,
    ) -> None:
        self._invocations = invocations
        self._substeps = substeps
        self._q_target = q_target if q_target is not None else [float(x) for x in FRANKA_HOME_Q_RAD]
        self._dq_post = dq_post if dq_post is not None else [0.05] * 7
        self._torque_violation = torque_violation
        self._collision_violation = collision_violation
        self._reject_controller = reject_controller
        self._drift_post_action = drift_post_action
        self._flip_peg_post_action = flip_peg_post_action
        self._shutdown_timed_out = shutdown_timed_out

        self._scene_spec = LivePegInHoleSceneSpec()
        geom = resolve_hole_geometry(self._scene_spec)
        if hole_override_xy is not None:
            geom["hole_center_xy_m"] = hole_override_xy
            geom["hole_mouth_xyz_m"] = (hole_override_xy[0], hole_override_xy[1], 0.035)
        self._resolved_hole_geometry = geom
        self._peg_hand_joint_prim_path = "/World/envs/env_0/PegHandFixedJoint"
        self.reset_specs: List[dict] = []

        hand_pos = np.array([0.3394, 0.0, 0.3628], dtype=np.float32)
        hand_quat = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        peg_pos, peg_quat = compute_expected_peg_pose_from_hand(
            hand_pos, hand_quat, self._scene_spec.peg_attachment
        )
        bs = np.zeros((1, 1, 13), dtype=np.float32)
        bs[0, 0, 0:3] = hand_pos
        bs[0, 0, 3:7] = hand_quat

        self._franka = SimpleNamespace(
            joint_names=JOINT_NAMES,
            body_names=["panda_hand"],
            data=SimpleNamespace(body_state_w=bs),
        )
        self._peg = SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=peg_pos.reshape(1, 3).copy(),
                root_quat_w=peg_quat.reshape(1, 4).copy(),
            )
        )

    def start(self):
        return {
            "scene_spec_present": True,
            "joint_names": JOINT_NAMES,
            "peg_hand_joint_prim_path": self._peg_hand_joint_prim_path,
        }

    def reset_episode(self, episode_spec: dict):
        self.reset_specs.append(dict(episode_spec))
        return {
            "reset_ok": True,
            "initial_q_rad": [float(x) for x in FRANKA_HOME_Q_RAD],
            "initial_dq_rad_s": [0.0] * 7,
            "initial_state_result": {"applied": True, "validation": {"valid": True}},
        }

    def step_control(self, step_idx: int, substeps: int) -> dict[str, Any]:
        if self._reject_controller:
            raise ValueError("Controller rejected unsafe/singular action: singular_jacobian")
        if self._drift_post_action:
            self._peg.data.root_pos_w[0, 2] -= 0.05
        if self._flip_peg_post_action:
            self._peg.data.root_quat_w[0] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return {
            "simulation_step": self._substeps,
            "controller_invocation_count": self._invocations,
            "task_stage": "approach",
            "operational_mode": 0,
            "q_rad": [float(x) for x in FRANKA_HOME_Q_RAD],
            "dq_rad_s": list(self._dq_post),
            "q_target_rad": list(self._q_target),
            "applied_torque_nm": [0.2] * 7,
            "computed_torque_nm": [0.2] * 7,
            "contact_force_n": [0.0, 0.0, 0.0],
            "wrench_6d": None,
            "peg_tip_position_m": [0.3394, 0.0, 0.1994],
            "hole_relative_position_m": [-0.1606, 0.0, 0.1644],
            "torque_limit_violation": self._torque_violation,
            "collision_violation": self._collision_violation,
            "availability": {"wrench_6d": "UNAVAILABLE", "contact_force_n": "AVAILABLE"},
        }

    def shutdown(self):
        if self._shutdown_timed_out:
            return {"shutdown_ok": False, "shutdown_timed_out": True, "errors": ["timeout"]}
        return {"shutdown_ok": True, "shutdown_timed_out": False, "errors": []}


def test_one_action_passes_with_no_episode_or_persistence_side_effects() -> None:
    backend = _FakeRepairedBackend()
    res = run_one_action_repaired_smoke_test(
        owner_approved=True, eula_accepted=True, runtime_report=RT_READY, backend=backend
    )
    assert res["status"] == "ONE_ACTION_QUALIFIED"
    assert res["ONE_ACTION_REPAIRED_VERIFIED"] is True
    assert res["controller_invocation_count"] == 1
    assert res["physics_substeps_executed"] == 5
    assert res["live_episode_collected"] is False
    assert res["persistent_volume_written"] is False
    assert res["training_occurred"] is False
    assert "episode_id" not in backend.reset_specs[0]

    app_mod = _load_modal_sim_app()
    parsed = app_mod.extract_inline_qualification_report("[INFO] banner\n" + json.dumps(res))
    assert parsed == res
    cls, errs = app_mod.classify_phase23x_one_action_result(parsed)
    assert cls == "ONE_ACTION_QUALIFIED"
    assert errs == []


def test_one_action_rejects_bad_shape_non_finite_and_controller_rejection() -> None:
    r_shape = run_one_action_repaired_smoke_test(
        owner_approved=True, eula_accepted=True, runtime_report=RT_READY,
        backend=_FakeRepairedBackend(q_target=[0.0] * 6),
    )
    assert r_shape["status"] == "BLOCKED"
    assert r_shape["CONTROLLER_ACTION_VALIDATED"] is False

    r_nan = run_one_action_repaired_smoke_test(
        owner_approved=True, eula_accepted=True, runtime_report=RT_READY,
        backend=_FakeRepairedBackend(q_target=[float("nan")] + [0.0] * 6),
    )
    assert r_nan["status"] == "BLOCKED"
    assert r_nan["CONTROLLER_ACTION_VALIDATED"] is False

    r_rej = run_one_action_repaired_smoke_test(
        owner_approved=True, eula_accepted=True, runtime_report=RT_READY,
        backend=_FakeRepairedBackend(reject_controller=True),
    )
    assert r_rej["status"] == "BLOCKED"
    assert r_rej["controller_rejected"] is True


def test_one_action_rejects_wrong_counts_safety_violations_and_scene_failures() -> None:
    assert run_one_action_repaired_smoke_test(
        owner_approved=True, eula_accepted=True, runtime_report=RT_READY,
        backend=_FakeRepairedBackend(invocations=2),
    )["status"] == "BLOCKED"

    assert run_one_action_repaired_smoke_test(
        owner_approved=True, eula_accepted=True, runtime_report=RT_READY,
        backend=_FakeRepairedBackend(substeps=4),
    )["status"] == "BLOCKED"

    r_vel = run_one_action_repaired_smoke_test(
        owner_approved=True, eula_accepted=True, runtime_report=RT_READY,
        backend=_FakeRepairedBackend(dq_post=[3.0] * 7),
    )
    assert r_vel["status"] == "BLOCKED"
    assert r_vel["SAFETY_LIMITS_VERIFIED"] is False

    assert run_one_action_repaired_smoke_test(
        owner_approved=True, eula_accepted=True, runtime_report=RT_READY,
        backend=_FakeRepairedBackend(torque_violation=True),
    )["SAFETY_LIMITS_VERIFIED"] is False

    r_drift = run_one_action_repaired_smoke_test(
        owner_approved=True, eula_accepted=True, runtime_report=RT_READY,
        backend=_FakeRepairedBackend(drift_post_action=True),
    )
    assert r_drift["status"] == "BLOCKED"
    assert r_drift["POST_ACTION_SCENE_INTEGRITY_VERIFIED"] is False

    r_flip = run_one_action_repaired_smoke_test(
        owner_approved=True, eula_accepted=True, runtime_report=RT_READY,
        backend=_FakeRepairedBackend(flip_peg_post_action=True),
    )
    assert r_flip["status"] == "BLOCKED"
    assert r_flip["POST_ACTION_SCENE_INTEGRITY_VERIFIED"] is False


def test_one_action_forced_exit_classification_and_modal_dry_run() -> None:
    exits: List[int] = []
    res = run_one_action_repaired_smoke_test(
        owner_approved=True, eula_accepted=True, runtime_report=RT_READY,
        backend=_FakeRepairedBackend(shutdown_timed_out=True),
        allow_forced_exit=True,
        exit_fn=lambda code: exits.append(code),
    )
    assert exits == [0]
    assert res["status"] == "ONE_ACTION_QUALIFIED_WITH_FORCED_EXIT"
    assert res["shutdown_mode"] == "FORCED_EXIT"

    app_mod = _load_modal_sim_app()
    assert app_mod.classify_phase23x_one_action_result(res, allow_forced_exit=False)[0] == "BLOCKED"
    assert app_mod.classify_phase23x_one_action_result(res, allow_forced_exit=True)[0] == "ONE_ACTION_QUALIFIED_WITH_FORCED_EXIT"
    assert app_mod.classify_phase23x_one_action_result(dict(res, shutdown_mode="GRACEFUL"), allow_forced_exit=True)[0] == "BLOCKED"
    assert app_mod.classify_phase23x_one_action_result({}, allow_forced_exit=True)[0] == "BLOCKED"

    cfg = ModalJobConfig(
        job_id="phase23x-one-action-dry-run",
        job_kind="phase23x_one_action_repaired_smoke_test",
        max_duration_seconds=300,
    )
    plan = plan_or_validate_modal_job(cfg)
    assert plan["status"] == "DRY_RUN_ONLY"
    assert plan["gpu_provisioned"] is False
    assert plan["credits_spent"] == 0.0
