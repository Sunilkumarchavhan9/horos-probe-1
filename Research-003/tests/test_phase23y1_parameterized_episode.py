"""Regression tests for Phase 2.3Y.1 parameterized single-episode collector & scene integrity."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    NOMINAL_HOLE_CENTER_XY,
)
from probe1_3d.isaac_live_scene import (
    compute_expected_peg_pose_from_hand,
    resolve_hole_geometry,
)
from probe1_world_model.phase20_sim_runner import (
    EXPECTED_CONTROL_STEPS,
    load_verified_target_episode,
)
from probe1_world_model.phase21_episode_collector import IsaacLabFrankaBackend
from probe1_world_model.phase23m_single_episode_gate import CANONICAL_MANIFEST_SHA256
from probe1_world_model.phase23p_single_episode_collector import run_single_diagnostic_episode
from probe1_world_model.phase23r_initial_state import (
    CANONICAL_ARM_JOINT_NAMES,
    CANONICAL_FINGER_JOINT_NAMES,
)

EP01_ID = "p16_nominal_approach_01"
EP00_ID = "p16_nominal_approach_00"
JOINT_NAMES = list(CANONICAL_ARM_JOINT_NAMES + CANONICAL_FINGER_JOINT_NAMES)
MANIFEST_PATH = Path(__file__).resolve().parents[1] / "reports" / "phase1_6" / "pilot_plan_manifest.json"


def _load_modal_sim_app():
    app_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_sim_app.py"
    spec = importlib.util.spec_from_file_location("modal_sim_app_p23y1", app_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class _FakeParamBackend:
    def __init__(
        self,
        ep_spec: Dict[str, Any],
        *,
        pre_drift: bool = False,
        post_drift: bool = False,
        hole_mismatch: bool = False,
        flip_peg_post: bool = False,
    ) -> None:
        self._ep_spec = dict(ep_spec)
        self._pre_drift = pre_drift
        self._post_drift = post_drift
        self._hole_mismatch = hole_mismatch
        self._flip_peg_post = flip_peg_post

        builder = IsaacLabFrankaBackend(headless=True, episode_spec=ep_spec)
        self._scene_spec = builder._build_scene_spec(ep_spec)
        self._resolved_hole_geometry = resolve_hole_geometry(self._scene_spec)
        if hole_mismatch:
            self._resolved_hole_geometry["hole_center_xy_m"] = (0.99, 0.99)
        self._peg_hand_joint_prim_path = "/World/envs/env_0/PegHandFixedJoint"
        self.step_calls = 0

        hand_pos = np.array([0.3394, 0.0, 0.3628], dtype=np.float32)
        hand_quat = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        peg_pos, peg_quat = compute_expected_peg_pose_from_hand(
            hand_pos, hand_quat, self._scene_spec.peg_attachment
        )
        if pre_drift:
            peg_pos = peg_pos + np.array([0.0, 0.0, -0.05], dtype=np.float32)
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
            "configured_scene_params": {
                "peg_mass_kg": float(self._scene_spec.peg.mass_kg),
                "static_friction": float(self._scene_spec.material.static_friction),
                "dynamic_friction": float(self._scene_spec.material.dynamic_friction),
                "hole_center_xy_m": list(self._scene_spec.hole.center_xy),
            },
        }

    def reset_episode(self, ep_spec: dict):
        return {
            "reset_ok": True,
            "initial_q_rad": [float(x) for x in FRANKA_HOME_Q_RAD],
            "initial_dq_rad_s": [0.0] * 7,
            "initial_state_result": {"applied": True, "validation": {"valid": True}},
        }

    def step_control(self, step_idx: int, substeps: int) -> dict[str, Any]:
        self.step_calls += 1
        if step_idx == EXPECTED_CONTROL_STEPS - 1:
            if self._post_drift:
                self._peg.data.root_pos_w[0, 2] -= 0.05
            if self._flip_peg_post:
                self._peg.data.root_quat_w[0] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return {
            "timestamp_ns": (step_idx + 1) * 10_000_000,
            "simulation_step": (step_idx + 1) * substeps,
            "control_step_idx": step_idx,
            "controller_invocation_count": step_idx + 1,
            "task_stage": "terminal" if step_idx == EXPECTED_CONTROL_STEPS - 1 else "approach",
            "operational_mode": 4 if step_idx == EXPECTED_CONTROL_STEPS - 1 else 0,
            "q_rad": [float(x) for x in FRANKA_HOME_Q_RAD],
            "dq_rad_s": [0.01] * 7,
            "q_target_rad": [float(x) for x in FRANKA_HOME_Q_RAD],
            "applied_torque_nm": [0.1] * 7,
            "computed_torque_nm": [0.1] * 7,
            "contact_force_n": [0.0, 0.0, 0.0],
            "wrench_6d": None,
            "peg_tip_position_m": [0.3394, 0.0, 0.1994],
            "peg_tip_velocity_m_s": [0.0, 0.0, 0.0],
            "hole_relative_position_m": [0.0, 0.0, 0.1644],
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


def test_manifest_to_scene_spec_applies_exact_ep01_physics_and_hole_offset() -> None:
    ep_spec = load_verified_target_episode(
        MANIFEST_PATH, expected_sha256=CANONICAL_MANIFEST_SHA256, episode_id=EP01_ID
    )["episode_spec"]
    backend = IsaacLabFrankaBackend(headless=True, episode_spec=ep_spec)
    scene_spec = backend._build_scene_spec()
    assert scene_spec.peg.mass_kg == pytest.approx(0.35)
    assert scene_spec.material.static_friction == pytest.approx(0.45)
    assert scene_spec.material.dynamic_friction == pytest.approx(0.38)
    assert scene_spec.hole.center_xy[0] == pytest.approx(NOMINAL_HOLE_CENTER_XY[0] - 0.0074)
    assert scene_spec.hole.center_xy[1] == pytest.approx(NOMINAL_HOLE_CENTER_XY[1] - 0.01173)
    geom = resolve_hole_geometry(scene_spec)
    assert geom["hole_center_xy_m"] == scene_spec.hole.center_xy


def test_collects_and_persists_ep01_with_full_scene_integrity(tmp_path: Path) -> None:
    ep_spec = load_verified_target_episode(
        MANIFEST_PATH, expected_sha256=CANONICAL_MANIFEST_SHA256, episode_id=EP01_ID
    )["episode_spec"]
    out_path = tmp_path / EP01_ID / f"{EP01_ID}.json"
    res = run_single_diagnostic_episode(
        episode_id=EP01_ID,
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=True,
        output_path=out_path,
        backend=_FakeParamBackend(ep_spec),
        require_scene_integrity_validation=True,
    )
    assert res["status"] == "EPISODE_COLLECTED_GRACEFUL"
    assert res["episode_id"] == EP01_ID
    assert res["persisted"] is True
    assert res["scene_integrity_pre"]["SCENE_INTEGRITY_VERIFIED"] is True
    assert res["scene_integrity_post"]["SCENE_INTEGRITY_VERIFIED"] is True
    assert res["configured_scene_params"]["peg_mass_kg"] == pytest.approx(0.35)
    assert res["configured_scene_params"]["static_friction"] == pytest.approx(0.45)
    assert res["configured_scene_params"]["dynamic_friction"] == pytest.approx(0.38)
    assert out_path.is_file()

    # Duplicate output path rejected before starting simulator.
    with pytest.raises(FileExistsError):
        run_single_diagnostic_episode(
            episode_id=EP01_ID,
            owner_authorized=True,
            execution_authorized=1,
            approve_remote_artifact_write=True,
            output_path=out_path,
            backend=_FakeParamBackend(ep_spec),
        )


def test_rejects_missing_and_unknown_episode_ids() -> None:
    with pytest.raises(ValueError):
        run_single_diagnostic_episode(episode_id="")
    with pytest.raises(ValueError):
        run_single_diagnostic_episode(episode_id="p16_does_not_exist_99", owner_authorized=True, execution_authorized=1)


def test_scene_integrity_failures_abort_before_and_after_execution() -> None:
    ep_spec = load_verified_target_episode(
        MANIFEST_PATH, expected_sha256=CANONICAL_MANIFEST_SHA256, episode_id=EP01_ID
    )["episode_spec"]

    pre_fail = run_single_diagnostic_episode(
        episode_id=EP01_ID,
        owner_authorized=True,
        execution_authorized=1,
        backend=_FakeParamBackend(ep_spec, pre_drift=True),
        require_scene_integrity_validation=True,
    )
    assert pre_fail["status"] == "ABORTED_PRE_SCENE_INTEGRITY"
    assert pre_fail["completed_control_steps"] == 0

    post_fail = run_single_diagnostic_episode(
        episode_id=EP01_ID,
        owner_authorized=True,
        execution_authorized=1,
        backend=_FakeParamBackend(ep_spec, post_drift=True),
        require_scene_integrity_validation=True,
    )
    assert post_fail["status"] == "ABORTED_POST_SCENE_INTEGRITY"
    assert post_fail["validation"]["qualified"] is False

    flip_fail = run_single_diagnostic_episode(
        episode_id=EP01_ID,
        owner_authorized=True,
        execution_authorized=1,
        backend=_FakeParamBackend(ep_spec, flip_peg_post=True),
        require_scene_integrity_validation=True,
    )
    assert flip_fail["status"] == "ABORTED_POST_SCENE_INTEGRITY"


def test_modal_cli_parameterization_isolates_ep01_from_ep00() -> None:
    app_mod = _load_modal_sim_app()
    cmd, rep_file, _ = app_mod.build_modal_worker_command(
        job_id="phase23y-ep01-01",
        job_kind="phase23p_single_episode",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="/vol/sim_outputs/datasets/p16_nominal_approach_01",
        approver_identity="owner",
        eula_accepted_at="2026-12-29T00:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        owner_authorized=True,
        execution_authorized=1,
        episode_id=EP01_ID,
        allow_forced_exit=True,
    )
    assert EP01_ID in cmd
    assert EP00_ID not in " ".join(cmd)
    assert "--require-scene-integrity-validation" in cmd
    assert rep_file == f"{EP01_ID}.json"

    fake_report = {
        "status": "EPISODE_COLLECTED_GRACEFUL",
        "episode_id": EP01_ID,
        "training_occurred": False,
        "completed_control_steps": 400,
        "physics_substeps_executed": 2000,
        "observation_frame_count": 80,
        "validation": {"qualified": True},
        "persisted": True,
        "persistence_info": {"episode_independently_readable": True},
    }
    assert app_mod.classify_phase23p_single_episode_result(fake_report, expected_episode_id=EP01_ID)[0] == "EPISODE_COLLECTED_GRACEFUL"
    assert app_mod.classify_phase23p_single_episode_result(fake_report, expected_episode_id=EP00_ID)[0] == "BLOCKED"
