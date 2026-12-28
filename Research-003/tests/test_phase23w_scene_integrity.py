"""Unit tests for Phase 2.3W scene-integrity repair, validator, smoke test, and Modal dispatch."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD, _franka_7dof_kinematics
from probe1_3d.isaac_live_scene import (
    LivePegInHoleSceneSpec,
    PegHandAttachmentSpec,
    compute_expected_peg_pose_from_hand,
    compute_peg_endpoints_w,
    resolve_hole_geometry,
)
from probe1_3d.modal_sim_infra import ModalJobConfig, plan_or_validate_modal_job
from probe1_world_model.phase23r_initial_state import (
    CANONICAL_ARM_JOINT_NAMES,
    CANONICAL_FINGER_JOINT_NAMES,
)

FRANKA_NINE_DOF_JOINT_NAMES = CANONICAL_ARM_JOINT_NAMES + CANONICAL_FINGER_JOINT_NAMES
from probe1_world_model.phase23w_scene_integrity import validate_scene_integrity
from probe1_world_model.phase23w_scene_integrity_smoke_test import run_scene_integrity_smoke_test


def _load_modal_sim_app():
    app_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_sim_app.py"
    spec = importlib.util.spec_from_file_location("modal_sim_app_p23w", app_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _rot_x_180_quat_wxyz() -> np.ndarray:
    return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)


def test_peg_endpoints_pointing_down_when_attached_to_hand() -> None:
    T, _, _, _ = _franka_7dof_kinematics(FRANKA_HOME_Q_RAD)
    assert float(T[2, 2]) == pytest.approx(-1.0, abs=1e-4)

    hand_quat = _rot_x_180_quat_wxyz()
    hand_pos = np.array([0.3394, 0.0, 0.3628], dtype=np.float32)
    att = PegHandAttachmentSpec()
    peg_pos, peg_quat = compute_expected_peg_pose_from_hand(hand_pos, hand_quat, att)
    ep = compute_peg_endpoints_w(peg_pos, peg_quat, peg_length_m=0.060, hand_quat_wxyz=hand_quat)
    assert ep["pointing_down_in_world"] is True
    assert ep["aligned_with_hand_z"] is True
    assert float(ep["insertion_tip_w"][2]) < float(ep["local_neg_z_endpoint_w"][2])
    assert float(ep["peg_root_w"][2] - ep["insertion_tip_w"][2]) == pytest.approx(0.030, abs=1e-5)


def test_resolve_hole_geometry_single_source_of_truth() -> None:
    spec = LivePegInHoleSceneSpec()
    geom = resolve_hole_geometry(spec)
    assert geom["hole_center_xy_m"] == spec.hole.center_xy
    assert geom["hole_mouth_xyz_m"] == (spec.hole.center_xy[0], spec.hole.center_xy[1], spec.hole.hole_depth_m)
    assert len(geom["wall_prim_paths"]) == 4


def test_validate_scene_integrity_passes_and_fails_closed() -> None:
    hand_pos = np.array([0.50, 0.0, 0.30], dtype=np.float32)
    hand_quat = _rot_x_180_quat_wxyz()
    att = PegHandAttachmentSpec()
    peg_pos, peg_quat = compute_expected_peg_pose_from_hand(hand_pos, hand_quat, att)

    ok = validate_scene_integrity(
        franka_scene_ready=True,
        hand_pos_w=hand_pos,
        hand_quat_wxyz=hand_quat,
        peg_pos_w=peg_pos,
        peg_quat_wxyz=peg_quat,
        attachment=att,
        physical_hole_center_xy_m=(0.50, 0.0),
        controller_hole_center_xy_m=(0.50, 0.0),
        attachment_joint_prim_path="/World/envs/env_0/PegHandFixedJoint",
        initial_state_contract_verified=True,
    )
    assert ok["SCENE_INTEGRITY_VERIFIED"] is True
    assert ok["errors"] == []

    bad_hole = validate_scene_integrity(
        franka_scene_ready=True,
        hand_pos_w=hand_pos,
        hand_quat_wxyz=hand_quat,
        peg_pos_w=peg_pos,
        peg_quat_wxyz=peg_quat,
        attachment=att,
        physical_hole_center_xy_m=(0.50, 0.0),
        controller_hole_center_xy_m=(0.49641, 0.0144),
        initial_state_contract_verified=True,
    )
    assert bad_hole["HOLE_GEOMETRY_CONSISTENT"] is False
    assert bad_hole["SCENE_INTEGRITY_VERIFIED"] is False

    bad_att = validate_scene_integrity(
        franka_scene_ready=True,
        hand_pos_w=hand_pos,
        hand_quat_wxyz=hand_quat,
        peg_pos_w=peg_pos + np.array([0.0, 0.0, -0.05], dtype=np.float32),
        peg_quat_wxyz=peg_quat,
        attachment=att,
        physical_hole_center_xy_m=(0.50, 0.0),
        controller_hole_center_xy_m=(0.50, 0.0),
        initial_state_contract_verified=True,
    )
    assert bad_att["PEG_HAND_ATTACHMENT_VERIFIED"] is False
    assert bad_att["SCENE_INTEGRITY_VERIFIED"] is False


class _FakeSceneBackend:
    def __init__(self, *, drift_on_step: bool = False, shutdown_timed_out: bool = False) -> None:
        self.physics_dt_s = 0.002
        self._drift_on_step = drift_on_step
        self._shutdown_timed_out = shutdown_timed_out
        self._scene_spec = LivePegInHoleSceneSpec()
        self._resolved_hole_geometry = resolve_hole_geometry(self._scene_spec)
        self._peg_hand_joint_prim_path = "/World/envs/env_0/PegHandFixedJoint"
        self._hand_pos = np.array([0.50, 0.0, 0.30], dtype=np.float32)
        self._hand_quat = _rot_x_180_quat_wxyz()
        peg_pos, peg_quat = compute_expected_peg_pose_from_hand(
            self._hand_pos, self._hand_quat, self._scene_spec.peg_attachment
        )
        self._peg_pos = peg_pos.copy()
        self._peg_quat = peg_quat.copy()
        self.step_count = 0

        q_init = np.zeros((1, 9), dtype=np.float32)
        dq_init = np.zeros((1, 9), dtype=np.float32)
        bs = np.zeros((1, 1, 13), dtype=np.float32)
        bs[0, 0, 0:3] = self._hand_pos
        bs[0, 0, 3:7] = self._hand_quat

        def _write_joint_state(q, dq):
            q_init[:] = q
            dq_init[:] = dq

        self._franka = SimpleNamespace(
            joint_names=list(FRANKA_NINE_DOF_JOINT_NAMES),
            body_names=["panda_hand"],
            data=SimpleNamespace(joint_pos=q_init, joint_vel=dq_init, body_state_w=bs),
            write_joint_state_to_sim=_write_joint_state,
        )
        self._peg = SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=self._peg_pos.reshape(1, 3),
                root_quat_w=self._peg_quat.reshape(1, 4),
            )
        )
        self._sim_ctx = SimpleNamespace(reset=lambda: None, step=self._step)
        self._scene = SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: None)

    def _step(self, render: bool = False) -> None:
        self.step_count += 1
        if self._drift_on_step:
            self._peg.data.root_pos_w[0, 2] -= 0.01

    def start(self):
        return {
            "joint_names": list(FRANKA_NINE_DOF_JOINT_NAMES),
            "peg_hand_joint_prim_path": self._peg_hand_joint_prim_path,
        }

    def shutdown(self):
        if self._shutdown_timed_out:
            return {"shutdown_ok": False, "shutdown_timed_out": True, "errors": ["timeout"]}
        return {"shutdown_ok": True, "shutdown_timed_out": False, "errors": []}


def test_scene_integrity_smoke_test_passes_and_detects_drift() -> None:
    rt = {"runtime_verdict": "SIMULATOR_RUNTIME_READY"}
    res = run_scene_integrity_smoke_test(
        owner_approved=True,
        eula_accepted=True,
        runtime_report=rt,
        backend=_FakeSceneBackend(),
    )
    assert res["status"] == "SCENE_INTEGRITY_QUALIFIED"
    assert res["SCENE_INTEGRITY_VERIFIED"] is True
    assert res["physics_substeps_executed"] == 5
    assert res["controller_invocation_count"] == 0
    assert res["live_episode_collected"] is False
    assert res["persistent_volume_written"] is False
    assert res["training_occurred"] is False

    res_drift = run_scene_integrity_smoke_test(
        owner_approved=True,
        eula_accepted=True,
        runtime_report=rt,
        backend=_FakeSceneBackend(drift_on_step=True),
    )
    assert res_drift["status"] == "BLOCKED"
    assert res_drift["PEG_HAND_ATTACHMENT_VERIFIED"] is False
    assert res_drift["SCENE_INTEGRITY_VERIFIED"] is False


def test_modal_dry_run_and_classifier_for_phase23w() -> None:
    cfg = ModalJobConfig(
        job_id="phase23w-scene-integrity-dry-run",
        job_kind="phase23w_scene_integrity_smoke_test",
        max_duration_seconds=300,
    )
    plan = plan_or_validate_modal_job(cfg)
    assert plan["status"] == "DRY_RUN_ONLY"
    assert plan["gpu_provisioned"] is False
    assert plan["remote_image_built"] is False
    assert plan["credits_spent"] == 0.0

    app_mod = _load_modal_sim_app()
    cmd, rep_file, _ = app_mod.build_modal_worker_command(
        job_id="phase23w-01",
        job_kind="phase23w_scene_integrity_smoke_test",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="",
        approver_identity="",
        eula_accepted_at="",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        allow_forced_exit=True,
    )
    assert any("phase23w_scene_integrity_smoke_test.py" in x for x in cmd)
    assert rep_file == "phase23w_scene_integrity_smoke_test_inline.json"

    res = run_scene_integrity_smoke_test(
        owner_approved=True,
        eula_accepted=True,
        runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY"},
        backend=_FakeSceneBackend(),
    )
    cls, errs = app_mod.classify_phase23w_scene_integrity_result(res)
    assert cls == "SCENE_INTEGRITY_QUALIFIED"
    assert errs == []
