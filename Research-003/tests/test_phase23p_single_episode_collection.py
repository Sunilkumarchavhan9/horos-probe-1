"""Phase 2.3P regression tests — single-episode collector, safety telemetry & persistence."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from probe1_world_model.phase20_sim_runner import (
    EXPECTED_CONTROL_STEPS,
    EXPECTED_OBS_FRAMES,
    EXPECTED_SUBSTEPS_PER_CONTROL,
    TARGET_EPISODE_ID,
)
from probe1_world_model.phase23m_single_episode_gate import (
    CANONICAL_MANIFEST_SHA256,
)
from probe1_world_model.phase23p_single_episode_collector import (
    EXACT_OBS_STEP_INDICES,
    EXPECTED_PHYSICS_SUBSTEPS,
    compute_actuator_limit_telemetry,
    run_single_diagnostic_episode,
)


class _FakeEpisodeBackend:
    """Deterministic fake backend simulating 400 steps of p16_nominal_approach_00."""

    def __init__(
        self,
        *,
        shutdown_ok: bool = True,
        shutdown_timed_out: bool = False,
        fail_at_step: Optional[int] = None,
        fail_exc: Optional[Exception] = None,
        bad_torque_at_step: Optional[int] = None,
        collision_at_step: Optional[int] = None,
        missing_obs_at_step: Optional[int] = None,
    ) -> None:
        self.shutdown_ok = shutdown_ok
        self.shutdown_timed_out = shutdown_timed_out
        self.fail_at_step = fail_at_step
        self.fail_exc = fail_exc
        self.bad_torque_at_step = bad_torque_at_step
        self.collision_at_step = collision_at_step
        self.missing_obs_at_step = missing_obs_at_step
        self.started = False
        self.reset_calls = 0
        self.step_calls = 0
        self.shutdown_calls = 0

    def start(self) -> Dict[str, Any]:
        self.started = True
        return {"scene_spec_present": True, "joint_names": [f"panda_joint{i}" for i in range(1, 8)]}

    def reset_episode(self, episode_spec: Dict[str, Any]) -> Dict[str, Any]:
        self.reset_calls += 1
        assert episode_spec["episode_id"] == TARGET_EPISODE_ID
        return {"reset_ok": True, "episode_id": episode_spec["episode_id"]}

    def step_control(self, step_idx: int, substeps: int) -> Dict[str, Any]:
        assert substeps == EXPECTED_SUBSTEPS_PER_CONTROL
        if self.fail_at_step is not None and step_idx == self.fail_at_step:
            raise (self.fail_exc or RuntimeError("injected simulator error"))
        self.step_calls += 1
        if self.missing_obs_at_step is not None and step_idx == self.missing_obs_at_step:
            return {"q_rad": None, "dq_rad_s": [0.0] * 7, "q_target_rad": [0.0] * 7}

        applied = [0.5, 1.0, -0.5, 2.0, 12.0, -3.0, -1.0]
        computed = [0.5, 1.0, -0.5, 2.0, 12.0321, -3.0, -1.0]
        if self.bad_torque_at_step is not None and step_idx == self.bad_torque_at_step:
            applied[4] = 15.0  # Unclipped violation above 12.0 Nm hardware limit

        return {
            "timestamp_ns": int((step_idx + 1) * substeps * 2_000_000),
            "simulation_step": int((step_idx + 1) * substeps),
            "control_step_idx": int(step_idx),
            "controller_invocation_count": int(step_idx + 1),
            "task_stage": "approach",
            "operational_mode": 0,
            "arm_joint_ids": [0, 1, 2, 3, 4, 5, 6],
            "q_rad": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
            "dq_rad_s": [-0.1, -0.5, 0.2, -1.0, -1.5, 0.4, 0.2],
            "q_target_rad": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
            "applied_torque_nm": applied,
            "computed_torque_nm": computed,
            "contact_force_n": [0.0, 0.0, 0.0],
            "wrench_6d": None,
            "peg_tip_position_m": [0.5, 0.0, 0.14],
            "peg_tip_velocity_m_s": [0.0, 0.0, -0.05],
            "hole_relative_position_m": [0.00359, -0.0144, 0.105],
            "collision_violation": bool(self.collision_at_step == step_idx),
            "torque_limit_violation": False,
            "availability": {
                "applied_torque_nm": "AVAILABLE",
                "computed_torque_nm": "AVAILABLE",
                "contact_force_n": "AVAILABLE",
                "wrench_6d": "UNAVAILABLE",
            },
        }

    def shutdown(self) -> Dict[str, Any]:
        self.shutdown_calls += 1
        return {"shutdown_ok": self.shutdown_ok, "shutdown_timed_out": self.shutdown_timed_out}


def test_actuator_limit_telemetry_matches_phase23o_live_j4_saturation() -> None:
    telem = compute_actuator_limit_telemetry(
        q_rad=[-0.00054, -0.018052, 0.002859, -0.036996, -0.03733, 0.035786, 0.036559],
        dq_rad_s=[-0.183, -1.05662, 0.248572, -2.17637, -2.610004, 1.020978, 0.353827],
        applied_torque_nm=[0.6834, 5.0682, -0.8838, 5.6731, 12.0, -6.4901, -2.9956],
        computed_torque_nm=[0.6834, 5.0682, -0.8838, 5.6731, 12.0321, -6.4901, -2.9956],
    )
    assert telem["torque_saturation"] is True
    assert telem["applied_torque_at_limit"][4] is True
    assert telem["computed_torque_exceeds_limit"][4] is True
    assert telem["applied_torque_exceeds_limit"] is False
    assert telem["applied_torque_margin_nm"][4] == 0.0
    assert telem["velocity_limit_margin_rad_s"][3] == pytest.approx(-0.00137, abs=1e-6)
    assert telem["velocity_limit_margin_rad_s"][4] == pytest.approx(-0.000004, abs=1e-6)


def test_gates_block_execution_wrong_episode_and_training() -> None:
    with pytest.raises(ValueError):
        run_single_diagnostic_episode(episode_id="p16_nominal_approach_01")
    with pytest.raises(PermissionError):
        run_single_diagnostic_episode(training_permitted=1)

    res = run_single_diagnostic_episode(
        owner_authorized=False,
        execution_authorized=0,
        approve_remote_artifact_write=False,
    )
    assert res["status"] == "EXECUTION_NOT_AUTHORIZED"
    assert res["completed_control_steps"] == 0
    assert res["persisted"] is False
    assert res["training_occurred"] is False
    assert res["manifest_integrity"]["configured_sha256"] == CANONICAL_MANIFEST_SHA256


def test_full_400_step_atomic_persist_readback_and_duplicate_rejection(tmp_path: Path) -> None:
    out_file = tmp_path / "p16_nominal_approach_00.json"
    backend = _FakeEpisodeBackend(shutdown_ok=True)
    res = run_single_diagnostic_episode(
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=True,
        output_path=out_file,
        backend=backend,
    )
    assert res["status"] == "EPISODE_COLLECTED_GRACEFUL"
    assert res["completed_control_steps"] == EXPECTED_CONTROL_STEPS == 400
    assert res["physics_substeps_executed"] == EXPECTED_PHYSICS_SUBSTEPS == 2000
    assert res["observation_frame_count"] == EXPECTED_OBS_FRAMES == 80
    assert len(EXACT_OBS_STEP_INDICES) == 80
    assert res["shutdown_mode"] == "GRACEFUL"
    assert res["forced_exit_requested"] is False
    assert res["persisted"] is True
    assert res["training_occurred"] is False
    assert backend.step_calls == 400
    assert backend.reset_calls == 1
    assert backend.shutdown_calls == 1
    assert out_file.exists()
    p_info = res["persistence_info"]
    assert p_info["episode_independently_readable"] is True
    assert p_info["file_sha256"] == hashlib.sha256(out_file.read_bytes()).hexdigest()

    # Duplicate write must be refused.
    with pytest.raises(FileExistsError):
        run_single_diagnostic_episode(
            owner_authorized=True,
            execution_authorized=1,
            approve_remote_artifact_write=True,
            output_path=out_file,
            backend=_FakeEpisodeBackend(shutdown_ok=True),
        )


def test_persistence_gate_keeps_artifact_unpersisted_when_false(tmp_path: Path) -> None:
    out_file = tmp_path / "should_not_exist.json"
    res = run_single_diagnostic_episode(
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=False,
        output_path=out_file,
        backend=_FakeEpisodeBackend(shutdown_ok=True),
    )
    assert res["status"] == "EPISODE_COLLECTED_GRACEFUL"
    assert res["persisted"] is False
    assert not out_file.exists()


def test_forced_exit_classification_is_separate_from_graceful() -> None:
    exits: List[int] = []
    res = run_single_diagnostic_episode(
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=False,
        backend=_FakeEpisodeBackend(shutdown_ok=False, shutdown_timed_out=True),
        allow_forced_exit=True,
        exit_fn=lambda code: exits.append(code),
    )
    assert exits == [0]
    assert res["status"] == "EPISODE_COLLECTED_WITH_FORCED_EXIT"
    assert res["shutdown_mode"] == "FORCED_EXIT"
    assert res["forced_exit_requested"] is True
    assert res["shutdown_info"]["shutdown_ok"] is False


@pytest.mark.parametrize(
    "kwargs,expected_status",
    [
        ({"fail_at_step": 10, "fail_exc": ValueError("controller rejected")}, "ABORTED_CONTROLLER_REJECTION"),
        ({"fail_at_step": 5, "fail_exc": RuntimeError("sim crash")}, "ABORTED_SIMULATOR_ERROR"),
        ({"bad_torque_at_step": 7}, "ABORTED_TORQUE_LIMIT_VIOLATION"),
        ({"collision_at_step": 3}, "ABORTED_COLLISION"),
        ({"missing_obs_at_step": 2}, "ABORTED_INVALID_OBSERVATION"),
    ],
)
def test_abort_conditions_fail_closed_and_never_mark_complete(
    tmp_path: Path, kwargs: Dict[str, Any], expected_status: str
) -> None:
    out_file = tmp_path / f"{expected_status}.json"
    res = run_single_diagnostic_episode(
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=True,
        output_path=out_file,
        backend=_FakeEpisodeBackend(**kwargs),
    )
    assert res["status"] == expected_status
    assert res["termination_reason"] == expected_status
    assert res["completed_control_steps"] < 400
    assert res["validation"]["qualified"] is False
    assert res["persisted"] is False
    assert not out_file.exists()
