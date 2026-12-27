"""Phase 2.3 tests: fail-closed live qualification gates & synthetic lifecycle check.

All unit tests run on CPU using explicitly labeled SYNTHETIC test doubles.
Live Modal L40S Isaac Sim 5.1.0 qualification test skips honestly when absent.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict

import pytest

from probe1_world_model.phase23_live_qualification import run_live_qualification


class _SyntheticSmokeBackend:
    def __init__(self) -> None:
        self.closed = False
        self.steps = 0

    def start(self) -> Dict[str, Any]:
        return {
            "backend": "SYNTHETIC_UNIT_TEST_ONLY",
            "scene_spec_present": True,
            "joint_names": [f"panda_joint{i + 1}" for i in range(7)],
            "contact_sensor_bound": True,
            "actuator_config_snapshot": None,
        }

    def reset_episode(self, episode_spec: Dict[str, Any]) -> Dict[str, Any]:
        return {"episode_id": episode_spec.get("episode_id"), "kind": episode_spec.get("kind"), "reset_ok": True}

    def step_control(self, step_idx: int, substeps: int) -> Dict[str, Any]:
        self.steps += substeps
        return {
            "timestamp_ns": (step_idx + 1) * 10_000_000,
            "simulation_step": self.steps,
            "q_rad": [0.0] * 7,
            "dq_rad_s": [0.0] * 7,
            "q_target_rad": [0.0] * 7,
            "applied_torque_nm": None,
            "computed_torque_nm": None,
            "contact_force_n": None,
            "wrench_6d": None,
            "availability": {
                "applied_torque_nm": "UNAVAILABLE",
                "computed_torque_nm": "UNAVAILABLE",
                "contact_force_n": "UNAVAILABLE",
                "wrench_6d": "UNAVAILABLE",
            },
        }

    def shutdown(self) -> Dict[str, Any]:
        self.closed = True
        return {"shutdown_ok": True}


def test_phase23_requires_owner_approval_and_eula() -> None:
    res = run_live_qualification(owner_approved=False, eula_accepted=False)
    assert res["status"] == "OWNER_APPROVAL_REQUIRED"
    assert res["verdicts"]["MODAL_RESOURCE_PROVISIONED"] is False
    assert res["live_episode_collected"] is False

    res_no_eula = run_live_qualification(owner_approved=True, eula_accepted=False)
    assert res_no_eula["status"] == "OWNER_APPROVAL_REQUIRED"


def test_phase23_blocks_when_runtime_not_ready() -> None:
    res = run_live_qualification(
        owner_approved=True,
        eula_accepted=True,
        runtime_report={"runtime_verdict": "REMOTE_GPU_REQUIRED", "blockers": ["os_mismatch"]},
    )
    assert res["status"] == "BLOCKED"
    assert res["verdicts"]["ISAAC_SIM_RUNTIME_READY"] is False


def test_phase23_synthetic_smoke_writes_four_artifacts(tmp_path: Path) -> None:
    backend = _SyntheticSmokeBackend()
    res = run_live_qualification(
        owner_approved=True,
        eula_accepted=True,
        smoke_control_steps=3,
        runtime_report={"runtime_verdict": "SIMULATOR_RUNTIME_READY", "blockers": []},
        backend=backend,
        output_dir=tmp_path,
    )
    assert res["status"] == "QUALIFIED"
    assert res["kind"] == "NEUTRAL_PHYSICS_ONLY_QUALIFICATION"
    assert res["physics_substeps_executed"] == 15
    assert backend.closed is True
    assert res["live_episode_collected"] is False
    assert res["training_occurred"] is False
    for name in ("modal_runtime.json", "simulator_startup.json", "franka_scene_runtime.json", "actuator_telemetry.json"):
        assert (tmp_path / name).is_file()


def test_live_modal_isaac_sim_phase23_gate() -> None:
    if importlib.util.find_spec("isaacsim") is None or importlib.util.find_spec("isaaclab") is None:
        pytest.skip("OWNER_APPROVAL_REQUIRED: Modal L40S Isaac Sim 5.1.0 not provisioned.")
