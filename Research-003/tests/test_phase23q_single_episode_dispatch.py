"""Phase 2.3Q regression tests — dedicated single-episode dispatch, initial-state & persistence gates."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict

import pytest

from probe1_3d.modal_sim_infra import (
    HumanApprovalGate,
    ModalJobConfig,
    ModalSimInfraConfig,
    NvidiaEulaAcceptanceRecord,
    plan_or_validate_modal_job,
)
from probe1_world_model.phase23p_single_episode_collector import (
    run_single_diagnostic_episode,
)

_MODAL_APP_PATH = Path(__file__).resolve().parents[1] / "scripts" / "modal_sim_app.py"


def _load_modal_sim_app():
    spec = importlib.util.spec_from_file_location("modal_sim_app_p23q", _MODAL_APP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeVelBackend:
    def __init__(self, *, init_dq=None, step_dq=None) -> None:
        self.init_dq = init_dq
        self.step_dq = step_dq or [-0.1, -0.5, 0.2, -1.0, -1.5, 0.4, 0.2]
        self.step_calls = 0

    def start(self) -> Dict[str, Any]:
        return {"scene_spec_present": True, "joint_names": [f"panda_joint{i}" for i in range(1, 8)]}

    def reset_episode(self, episode_spec: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "reset_ok": True,
            "episode_id": episode_spec["episode_id"],
            "initial_q_rad": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
            "initial_dq_rad_s": self.init_dq,
        }

    def step_control(self, step_idx: int, substeps: int) -> Dict[str, Any]:
        self.step_calls += 1
        return {
            "timestamp_ns": int((step_idx + 1) * substeps * 2_000_000),
            "simulation_step": int((step_idx + 1) * substeps),
            "control_step_idx": int(step_idx),
            "controller_invocation_count": int(step_idx + 1),
            "task_stage": "approach",
            "operational_mode": 0,
            "arm_joint_ids": [0, 1, 2, 3, 4, 5, 6],
            "q_rad": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
            "dq_rad_s": list(self.step_dq),
            "q_target_rad": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
            "applied_torque_nm": [0.5, 1.0, -0.5, 2.0, 6.0, -3.0, -1.0],
            "computed_torque_nm": [0.5, 1.0, -0.5, 2.0, 6.0, -3.0, -1.0],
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


def test_phase23p_single_episode_dispatch_never_uses_phase043() -> None:
    mod = _load_modal_sim_app()
    cmd, report_file, env_overrides = mod.build_modal_worker_command(
        job_id="phase23q-dispatch-test",
        job_kind="phase23p_single_episode",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="/vol/sim_outputs/datasets/phase23q-dispatch-test",
        approver_identity="owner",
        eula_accepted_at="2026-12-28T00:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        allow_forced_exit=True,
        owner_authorized=True,
        execution_authorized=1,
    )
    assert "phase23p_single_episode_collector.py" in " ".join(cmd)
    assert "run_phase043_collection.py" not in " ".join(cmd)
    assert "phase23_live_qualification.py" not in " ".join(cmd)
    assert "p16_nominal_approach_00" in cmd
    assert "--owner-authorized" in cmd
    assert "--allow-forced-exit" in cmd
    assert "--approve-remote-artifact-write" in cmd
    assert report_file == "p16_nominal_approach_00.json"
    assert env_overrides["ENABLE_CAMERAS"] == "0"


def test_phase23p_inline_only_omits_remote_persistence_flag() -> None:
    mod = _load_modal_sim_app()
    cmd, _, _ = mod.build_modal_worker_command(
        job_id="phase23q-inline-only",
        job_kind="phase23p_single_episode",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="",
        approver_identity="owner",
        eula_accepted_at="2026-12-28T00:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        allow_forced_exit=False,
    )
    assert "--approve-remote-artifact-write" not in cmd
    assert "--allow-forced-exit" not in cmd


def test_modal_dry_run_defaults_to_400_steps_and_zero_spend() -> None:
    cfg = ModalJobConfig(
        job_id="phase23q-dryrun",
        job_kind="phase23p_single_episode",
        dry_run=True,
        max_duration_seconds=600,
    )
    plan = plan_or_validate_modal_job(cfg, ModalSimInfraConfig(dry_run=True, timeout_seconds=600))
    assert plan["status"] == "DRY_RUN_ONLY"
    assert plan["episode_steps"] == 400
    assert plan["gpu_provisioned"] is False
    assert plan["remote_image_built"] is False
    assert plan["credits_spent"] == 0.0
    assert plan["cost_and_timeout_limitations"]["execution_isolation"]["retries"] == 0


def test_authorization_gates_remain_independent() -> None:
    eula = NvidiaEulaAcceptanceRecord(
        accepted=True,
        approver_identity="owner",
        accepted_at_utc="2026-12-28T00:00:00Z",
    )
    # Missing approve_paid_job_execution must block.
    gate_no_paid = HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=True,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=False,
        approve_remote_artifact_write=False,
        approver_identity="owner",
        eula_record=eula,
    )
    with pytest.raises(PermissionError):
        plan_or_validate_modal_job(
            ModalJobConfig(job_id="j1", job_kind="phase23p_single_episode", dry_run=False, approval=gate_no_paid),
            ModalSimInfraConfig(dry_run=False),
        )


def test_parent_classifier_rejects_incomplete_and_unpersisted_when_required() -> None:
    mod = _load_modal_sim_app()
    cls_none, errs_none = mod.classify_phase23p_single_episode_result(None)
    assert cls_none == "BLOCKED"
    assert errs_none

    good = {
        "status": "EPISODE_COLLECTED_WITH_FORCED_EXIT",
        "episode_id": "p16_nominal_approach_00",
        "completed_control_steps": 400,
        "physics_substeps_executed": 2000,
        "observation_frame_count": 80,
        "training_occurred": False,
        "validation": {"qualified": True},
        "persisted": False,
        "persistence_info": None,
    }
    cls_block, _ = mod.classify_phase23p_single_episode_result(good, allow_forced_exit=False)
    assert cls_block == "BLOCKED"

    cls_unpersisted, _ = mod.classify_phase23p_single_episode_result(
        good, allow_forced_exit=True, require_persisted=True
    )
    assert cls_unpersisted == "BLOCKED"

    cls_ok_inline, errs_ok = mod.classify_phase23p_single_episode_result(
        good, allow_forced_exit=True, require_persisted=False
    )
    assert cls_ok_inline == "EPISODE_COLLECTED_WITH_FORCED_EXIT"
    assert errs_ok == []


def test_nonzero_initial_velocity_and_velocity_limit_abort() -> None:
    b1 = _FakeVelBackend(init_dq=[0.0, -1.1, 0.0, -2.1125, -3.2417, 1.67, 2.6059])
    res1 = run_single_diagnostic_episode(
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=False,
        require_zero_initial_velocity=True,
        backend=b1,
    )
    assert res1["status"] == "BLOCKED_NONZERO_INITIAL_VELOCITY"
    assert res1["initial_state_audit"]["initial_velocity_nonzero"] is True
    assert b1.step_calls == 0

    b2 = _FakeVelBackend(init_dq=[0.0] * 7, step_dq=[0.0, 0.0, 0.0, -2.17637, 0.0, 0.0, 0.0])
    res2 = run_single_diagnostic_episode(
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=False,
        enforce_velocity_limit_abort=True,
        backend=b2,
    )
    assert res2["status"] == "ABORTED_VELOCITY_LIMIT_VIOLATION"
    assert res2["completed_control_steps"] == 1
    assert b2.step_calls == 1
