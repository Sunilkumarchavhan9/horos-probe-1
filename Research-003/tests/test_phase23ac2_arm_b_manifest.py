"""Regression tests for Phase 2.3AC.2 Arm B manifest integration and readiness."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_3d.isaac_live_scene import (
    compute_expected_peg_pose_from_hand,
    resolve_hole_geometry,
)
from probe1_world_model.phase20_sim_runner import EXPECTED_CONTROL_STEPS
from probe1_world_model.phase21_episode_collector import (
    CONTROLLER_VERSION_V2,
    IsaacLabFrankaBackend,
    resolve_controller_provenance,
)
from probe1_world_model.phase23p_single_episode_collector import (
    ARM_B_MANIFEST_SHA256,
    DEFAULT_ARM_B_MANIFEST_PATH,
    load_and_verify_arm_b_manifest,
    run_single_diagnostic_episode,
)
from probe1_world_model.phase23r_initial_state import (
    CANONICAL_ARM_JOINT_NAMES,
    CANONICAL_FINGER_JOINT_NAMES,
)

JOINT_NAMES = list(CANONICAL_ARM_JOINT_NAMES + CANONICAL_FINGER_JOINT_NAMES)
EP_B_ID = "p16_nominal_approach_v2_00"


def _load_modal_sim_app():
    app_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_sim_app.py"
    spec = importlib.util.spec_from_file_location("modal_sim_app_p23ac2", app_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class _FakeArmBBackend:
    def __init__(self, ep_spec: dict[str, Any]) -> None:
        self._scene_spec = IsaacLabFrankaBackend(
            headless=True, episode_spec=ep_spec, controller_version=CONTROLLER_VERSION_V2
        )._build_scene_spec(ep_spec)
        self._resolved_hole_geometry = resolve_hole_geometry(self._scene_spec)
        self._peg_hand_joint_prim_path = "/World/envs/env_0/PegHandFixedJoint"
        hand_pos = np.array([0.3394, 0.0, 0.3628], dtype=np.float32)
        hand_quat = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        peg_pos, peg_quat = compute_expected_peg_pose_from_hand(
            hand_pos, hand_quat, self._scene_spec.peg_attachment
        )
        bs = np.zeros((1, 1, 13), dtype=np.float32)
        bs[0, 0, 0:3] = hand_pos
        bs[0, 0, 3:7] = hand_quat
        self._franka = SimpleNamespace(
            joint_names=JOINT_NAMES, body_names=["panda_hand"], data=SimpleNamespace(body_state_w=bs)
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
            **resolve_controller_provenance(CONTROLLER_VERSION_V2),
        }

    def reset_episode(self, ep_spec: dict):
        return {
            "reset_ok": True,
            "initial_q_rad": [float(x) for x in FRANKA_HOME_Q_RAD],
            "initial_dq_rad_s": [0.0] * 7,
            "initial_state_result": {"applied": True, "validation": {"valid": True}},
        }

    def step_control(self, step_idx: int, substeps: int) -> dict[str, Any]:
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


def test_load_and_verify_arm_b_manifest_and_rejections(tmp_path: Path) -> None:
    loaded = load_and_verify_arm_b_manifest(
        DEFAULT_ARM_B_MANIFEST_PATH,
        expected_sha256=ARM_B_MANIFEST_SHA256,
        episode_id=EP_B_ID,
        controller_version=CONTROLLER_VERSION_V2,
    )
    assert loaded["episode_spec"]["episode_id"] == EP_B_ID
    assert loaded["manifest_sha256"] == ARM_B_MANIFEST_SHA256

    # Verify CRLF checkout invariance (.gitattributes uses '*.json text eol=crlf').
    crlf_copy = tmp_path / "arm_b_crlf.json"
    crlf_copy.write_bytes(DEFAULT_ARM_B_MANIFEST_PATH.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    loaded_crlf = load_and_verify_arm_b_manifest(
        crlf_copy,
        expected_sha256=ARM_B_MANIFEST_SHA256,
        episode_id=EP_B_ID,
        controller_version=CONTROLLER_VERSION_V2,
    )
    assert loaded_crlf["manifest_sha256"] == ARM_B_MANIFEST_SHA256

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_and_verify_arm_b_manifest(
            DEFAULT_ARM_B_MANIFEST_PATH,
            expected_sha256="0" * 64,
            episode_id=EP_B_ID,
            controller_version=CONTROLLER_VERSION_V2,
        )
    with pytest.raises(ValueError, match="episode mismatch"):
        load_and_verify_arm_b_manifest(
            DEFAULT_ARM_B_MANIFEST_PATH,
            expected_sha256=ARM_B_MANIFEST_SHA256,
            episode_id="p16_unknown",
            controller_version=CONTROLLER_VERSION_V2,
        )
    with pytest.raises(ValueError, match="controller_version mismatch"):
        load_and_verify_arm_b_manifest(
            DEFAULT_ARM_B_MANIFEST_PATH,
            expected_sha256=ARM_B_MANIFEST_SHA256,
            episode_id=EP_B_ID,
            controller_version="probe1_controller_v1",
        )
    with pytest.raises(FileNotFoundError):
        load_and_verify_arm_b_manifest(
            tmp_path / "missing.json",
            episode_id=EP_B_ID,
            controller_version=CONTROLLER_VERSION_V2,
        )


def test_arm_b_collects_and_persists_with_exact_provenance(tmp_path: Path) -> None:
    loaded = load_and_verify_arm_b_manifest(
        DEFAULT_ARM_B_MANIFEST_PATH,
        expected_sha256=ARM_B_MANIFEST_SHA256,
        episode_id=EP_B_ID,
        controller_version=CONTROLLER_VERSION_V2,
    )
    out = tmp_path / EP_B_ID / f"{EP_B_ID}.json"
    res = run_single_diagnostic_episode(
        episode_id=EP_B_ID,
        controller_version=CONTROLLER_VERSION_V2,
        arm_b_manifest_path=DEFAULT_ARM_B_MANIFEST_PATH,
        expected_arm_b_manifest_sha256=ARM_B_MANIFEST_SHA256,
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=True,
        output_path=out,
        backend=_FakeArmBBackend(loaded["episode_spec"]),
        require_scene_integrity_validation=True,
    )
    assert res["status"] == "EPISODE_COLLECTED_GRACEFUL"
    assert res["controller_version"] == CONTROLLER_VERSION_V2
    assert res["persisted"] is True
    assert res["manifest_plan_sha256"] == ARM_B_MANIFEST_SHA256
    assert out.is_file()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["controller_version"] == CONTROLLER_VERSION_V2
    assert saved["controller_commit"] == loaded["controller_provenance"]["controller_commit"]
    assert saved["controller_implementation_sha256"] == loaded["controller_provenance"]["controller_implementation_sha256"]


def test_modal_worker_command_propagates_arm_b_manifest_flags() -> None:
    app_mod = _load_modal_sim_app()
    cmd, rep_file, _ = app_mod.build_modal_worker_command(
        job_id="phase23ac-arm-b-01",
        job_kind="phase23p_single_episode",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="/vol/sim_outputs/datasets/p16_nominal_approach_v2_00",
        approver_identity="owner",
        eula_accepted_at="2026-12-29T00:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        episode_id=EP_B_ID,
        controller_version=CONTROLLER_VERSION_V2,
        arm_b_manifest_path="Research-003/reports/phase2_3/phase23ac_arm_b_manifest.json",
        expected_arm_b_manifest_sha256=ARM_B_MANIFEST_SHA256,
        owner_authorized=True,
        execution_authorized=1,
        allow_forced_exit=True,
    )
    assert "--arm-b-manifest-path" in cmd
    assert "--expected-arm-b-manifest-sha256" in cmd
    assert ARM_B_MANIFEST_SHA256 in cmd
    assert "--controller-version" in cmd and CONTROLLER_VERSION_V2 in cmd
    assert rep_file == f"{EP_B_ID}.json"
