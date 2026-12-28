"""Phase 2.3T regression tests — 9-DoF finger vel readback, velocity abort, dataset path & auth flags."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest

from probe1_world_model.phase23p_single_episode_collector import (
    run_single_diagnostic_episode,
)
from probe1_world_model.phase23r_initial_state import (
    CANONICAL_ARM_JOINT_NAMES,
    CANONICAL_FINGER_JOINT_NAMES,
    InitialStateContract,
    InitialStateStrategy,
    apply_deterministic_initial_state,
)
from probe1_world_model.phase23s_initial_state_smoke_test import (
    run_initial_state_smoke_test,
)

JOINT_NAMES_9DOF = list(CANONICAL_ARM_JOINT_NAMES) + list(CANONICAL_FINGER_JOINT_NAMES)
_MODAL_APP_PATH = Path(__file__).resolve().parents[1] / "scripts" / "modal_sim_app.py"


def _load_modal_sim_app():
    spec = importlib.util.spec_from_file_location("modal_sim_app_p23t", _MODAL_APP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeFrankaFingerVel:
    def __init__(self, *, bad_finger_vel: bool = False) -> None:
        self.data = SimpleNamespace(
            joint_pos=np.zeros((1, 9), dtype=np.float32),
            joint_vel=np.zeros((1, 9), dtype=np.float32),
        )
        self.bad_finger_vel = bad_finger_vel

    def write_joint_state_to_sim(self, q: Any, dq: Any) -> None:
        self.data.joint_pos = np.asarray(q, dtype=np.float32).copy()
        dq_arr = np.asarray(dq, dtype=np.float32).copy()
        if self.bad_finger_vel:
            dq_arr[0, 7] = 0.05  # Non-zero finger velocity mismatch
        self.data.joint_vel = dq_arr


class _FakeBackend:
    def __init__(self, *, bad_finger_vel: bool = False, over_vel: bool = False) -> None:
        self._franka = _FakeFrankaFingerVel(bad_finger_vel=bad_finger_vel)
        self._sim_ctx = SimpleNamespace(reset=lambda: None)
        self.over_vel = over_vel

    def start(self) -> Dict[str, Any]:
        return {"scene_spec_present": True, "joint_names": JOINT_NAMES_9DOF}

    def reset_episode(self, episode_spec: Dict[str, Any]) -> Dict[str, Any]:
        return {"reset_ok": True, "initial_q_rad": [0.0, -0.569, 0.0, -2.81, 0.0, 2.241, 0.785], "initial_dq_rad_s": [0.0] * 7}

    def step_control(self, step_idx: int, substeps: int) -> Dict[str, Any]:
        dq = [0.0, 0.0, 0.0, -2.20, 0.0, 0.0, 0.0] if self.over_vel else [0.0] * 7
        return {
            "timestamp_ns": int((step_idx + 1) * substeps * 2_000_000),
            "simulation_step": int((step_idx + 1) * substeps),
            "control_step_idx": int(step_idx),
            "controller_invocation_count": int(step_idx + 1),
            "task_stage": "approach",
            "operational_mode": 0,
            "arm_joint_ids": [0, 1, 2, 3, 4, 5, 6],
            "q_rad": [0.0, -0.569, 0.0, -2.81, 0.0, 2.241, 0.785],
            "dq_rad_s": dq,
            "q_target_rad": [0.0, -0.569, 0.0, -2.81, 0.0, 2.241, 0.785],
            "applied_torque_nm": [0.0] * 7,
            "computed_torque_nm": [0.0] * 7,
            "contact_force_n": [0.0, 0.0, 0.0],
            "wrench_6d": None,
            "peg_tip_position_m": [0.5, 0.0, 0.14],
            "peg_tip_velocity_m_s": [0.0, 0.0, -0.05],
            "hole_relative_position_m": [0.00359, -0.0144, 0.105],
            "collision_violation": False,
            "torque_limit_violation": False,
            "availability": {
                "applied_torque_nm": "AVAILABLE",
                "computed_torque_nm": "AVAILABLE",
                "contact_force_n": "AVAILABLE",
                "wrench_6d": "UNAVAILABLE",
            },
        }

    def shutdown(self) -> Dict[str, Any]:
        return {"shutdown_ok": True, "shutdown_timed_out": False}


def test_all_nine_velocities_verified_and_finger_vel_mismatch_fails_closed() -> None:
    res = apply_deterministic_initial_state(
        franka=_FakeFrankaFingerVel(bad_finger_vel=False),
        joint_names=JOINT_NAMES_9DOF,
        contract=InitialStateContract(strategy=InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL, readback_atol=1e-6),
    )
    assert res["finger_velocities_m_s"] == [0.0, 0.0]
    assert res["dq_all_rad_s"] == [0.0] * 9

    with pytest.raises(RuntimeError, match="finger velocities"):
        apply_deterministic_initial_state(
            franka=_FakeFrankaFingerVel(bad_finger_vel=True),
            joint_names=JOINT_NAMES_9DOF,
            contract=InitialStateContract(strategy=InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL, readback_atol=1e-6),
        )

    smoke = run_initial_state_smoke_test(
        owner_approved=True,
        eula_accepted=True,
        runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY"},
        backend=_FakeBackend(bad_finger_vel=False),
    )
    assert smoke["finger_velocities_m_s"] == [0.0, 0.0]


def test_velocity_limit_abort_enabled_by_default_blocks_persistence(tmp_path: Path) -> None:
    out_file = tmp_path / "p16_nominal_approach_00.json"
    res = run_single_diagnostic_episode(
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=True,
        output_path=out_file,
        backend=_FakeBackend(over_vel=True),
    )
    assert res["enforce_velocity_limit_abort"] is True
    assert res["status"] == "ABORTED_VELOCITY_LIMIT_VIOLATION"
    assert res["persisted"] is False
    assert not out_file.exists()


def test_modal_cli_propagates_explicit_episode_auth_and_dataset_dir() -> None:
    mod = _load_modal_sim_app()
    cmd_auth, report_name, _ = mod.build_modal_worker_command(
        job_id="phase23p-ep00-01",
        job_kind="phase23p_single_episode",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="/vol/sim_outputs/datasets/p16_nominal_approach_00",
        approver_identity="owner",
        eula_accepted_at="2026-12-28T00:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        allow_forced_exit=True,
        owner_authorized=True,
        execution_authorized=1,
    )
    assert "--enforce-velocity-limit-abort" in cmd_auth
    assert "--owner-authorized" in cmd_auth
    assert cmd_auth[cmd_auth.index("--execution-authorized") + 1] == "1"
    assert "/vol/sim_outputs/datasets/p16_nominal_approach_00/p16_nominal_approach_00.json" in cmd_auth
    assert report_name == "p16_nominal_approach_00.json"

    cmd_unauth, _, _ = mod.build_modal_worker_command(
        job_id="phase23p-ep00-01",
        job_kind="phase23p_single_episode",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="",
        approver_identity="owner",
        eula_accepted_at="2026-12-28T00:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        allow_forced_exit=False,
        owner_authorized=False,
        execution_authorized=0,
    )
    assert "--owner-authorized" not in cmd_unauth
    assert cmd_unauth[cmd_unauth.index("--execution-authorized") + 1] == "0"
    assert "--approve-remote-artifact-write" not in cmd_unauth
