"""Phase 2.3AC.6 regression tests for probe1_controller_v2_1 integration and 200-step diagnostic mode."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD, FRANKA_JOINT_LOWER_RAD
from probe1_3d.franka_peginhole_controller_v2_1 import (
    CONTROLLER_V2_1_VERSION,
    FrankaPegInHoleControllerV21,
)
from probe1_world_model.phase21_episode_collector import (
    ALLOWED_CONTROLLER_VERSIONS,
    CONTROLLER_V2_1_COMMIT,
    CONTROLLER_V2_1_EXPECTED_SHA256,
    CONTROLLER_VERSION_V2_1,
    build_controller_for_version,
    resolve_controller_provenance,
)
from probe1_world_model.phase23p_single_episode_collector import (
    ARM_B_MANIFEST_SHA256,
    DEFAULT_ARM_B_MANIFEST_PATH,
    run_single_diagnostic_episode,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODAL_APP_PATH = REPO_ROOT / "Research-003" / "scripts" / "modal_sim_app.py"


def _load_modal_app():
    spec = importlib.util.spec_from_file_location("modal_sim_app_p23ac6", MODAL_APP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _SyntheticDiagBackend:
    """Pure CPU fake backend for testing bounded 200-step diagnostic lifecycle."""

    def __init__(self, *, abort_step: int | None = None, radial_diverge_step: int | None = None):
        self.abort_step = abort_step
        self.radial_diverge_step = radial_diverge_step
        self.steps_run = 0
        self.shutdown_called = False

    def start(self) -> Dict[str, Any]:
        return {
            "backend": "synthetic_cpu_test_double",
            "scene_spec_present": True,
            "configured_scene_params": {
                "peg_mass_kg": 0.35,
                "static_friction": 0.45,
                "dynamic_friction": 0.38,
                "hole_center_xy_m": [0.4926, -0.01173],
            },
        }

    def reset_episode(self, ep_spec: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "reset_ok": True,
            "initial_q_rad": [float(x) for x in FRANKA_HOME_Q_RAD],
            "initial_dq_rad_s": [0.0] * 7,
        }

    def step_control(self, step_idx: int, substeps: int) -> Dict[str, Any]:
        self.steps_run += 1
        q = [float(x) for x in FRANKA_HOME_Q_RAD]
        if self.abort_step is not None and step_idx == self.abort_step:
            q[3] = float(FRANKA_JOINT_LOWER_RAD[3]) - 0.001
        if self.radial_diverge_step is not None and step_idx == self.radial_diverge_step:
            raise ValueError("ControllerV21 rejected action: radial_divergence_exceeded")
        # Peg moves smoothly closer in XY while holding altitude.
        rx = round(-0.15 + 0.0005 * step_idx, 6)
        return {
            "q_rad": q,
            "dq_rad_s": [0.0] * 7,
            "q_target_rad": q,
            "applied_torque_nm": [0.0] * 7,
            "computed_torque_nm": [0.0] * 7,
            "contact_force_n": [0.0, 0.0, 0.0],
            "peg_tip_position_m": [round(0.4926 + rx, 6), -0.01173, 0.075],
            "hole_relative_position_m": [rx, 0.0, 0.04],
            "task_stage": "approach",
            "collision_violation": False,
        }

    def shutdown(self) -> Dict[str, Any]:
        self.shutdown_called = True
        return {"shutdown_ok": True, "shutdown_timed_out": False}


def test_explicit_v2_1_selection_and_unknown_rejection() -> None:
    assert CONTROLLER_VERSION_V2_1 in ALLOWED_CONTROLLER_VERSIONS
    ctrl = build_controller_for_version(
        CONTROLLER_VERSION_V2_1, peg_radius_m=0.010, hole_radius_m=0.01045
    )
    assert isinstance(ctrl, FrankaPegInHoleControllerV21)
    assert ctrl.VERSION if hasattr(ctrl, "VERSION") else CONTROLLER_V2_1_VERSION == "probe1_controller_v2.1"

    with pytest.raises(ValueError, match="Unsupported controller_version"):
        build_controller_for_version("probe1_controller_v99", peg_radius_m=0.010, hole_radius_m=0.01045)


def test_v2_1_provenance_and_hash_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    prov = resolve_controller_provenance(CONTROLLER_VERSION_V2_1)
    assert prov["controller_version"] == CONTROLLER_VERSION_V2_1
    assert prov["controller_commit"] == CONTROLLER_V2_1_COMMIT
    assert prov["controller_source_path"] == "Research-003/src/probe1_3d/franka_peginhole_controller_v2_1.py"
    assert prov["controller_implementation_sha256"] == CONTROLLER_V2_1_EXPECTED_SHA256
    assert prov["controller_hash_algorithm"] == "sha256_raw_file_bytes"

    # Tampered expected SHA must fail closed.
    import probe1_world_model.phase21_episode_collector as p21

    monkeypatch.setitem(p21._EXPECTED_IMPL_SHA256, CONTROLLER_VERSION_V2_1, "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_controller_provenance(CONTROLLER_VERSION_V2_1)


def test_modal_worker_dispatch_and_classifier_diagnostic_mode() -> None:
    mod = _load_modal_app()
    cmd, report_name, _ = mod.build_modal_worker_command(
        job_id="phase23ac6-v21-diag-01",
        job_kind="phase23p_single_episode",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="",
        approver_identity="Sunil Kumar Chavhan",
        eula_accepted_at="2026-12-29T16:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        allow_forced_exit=True,
        owner_authorized=True,
        execution_authorized=1,
        episode_id="p16_nominal_approach_v2_00",
        controller_version=CONTROLLER_VERSION_V2_1,
        arm_b_manifest_path=str(DEFAULT_ARM_B_MANIFEST_PATH),
        expected_arm_b_manifest_sha256=ARM_B_MANIFEST_SHA256,
        diagnostic_mode=True,
        max_control_steps=200,
    )
    assert "--controller-version" in cmd and CONTROLLER_VERSION_V2_1 in cmd
    assert "--diagnostic-mode" in cmd
    assert "--max-control-steps" in cmd and "200" in cmd
    assert "--approve-remote-artifact-write" not in cmd
    assert report_name == "p16_nominal_approach_v2_00_diagnostic_probe1_controller_v2_1.json"

    with pytest.raises(ValueError, match="forbids remote output_dir"):
        mod.build_modal_worker_command(
            job_id="bad",
            job_kind="phase23p_single_episode",
            isaaclab_repo="/opt/IsaacLab",
            output_dir="/vol/sim_outputs/datasets/x",
            approver_identity="a",
            eula_accepted_at="2026-12-29T16:00:00Z",
            eula_version="v",
            eula_source="cli",
            owner_authorized=True,
            execution_authorized=1,
            episode_id="p16_nominal_approach_v2_00",
            controller_version=CONTROLLER_VERSION_V2_1,
            diagnostic_mode=True,
            max_control_steps=200,
        )

    good_rep = {
        "status": "DIAGNOSTIC_COMPLETED_GRACEFUL",
        "episode_id": "p16_nominal_approach_v2_00",
        "controller_version": CONTROLLER_VERSION_V2_1,
        "training_occurred": False,
        "persisted": False,
        "diagnostic_mode": True,
        "completed_control_steps": 200,
    }
    cls, errs = mod.classify_phase23p_single_episode_result(
        good_rep,
        expected_episode_id="p16_nominal_approach_v2_00",
        expected_controller_version=CONTROLLER_VERSION_V2_1,
        diagnostic_mode=True,
        expected_max_control_steps=200,
    )
    assert cls == "DIAGNOSTIC_COMPLETED_GRACEFUL" and errs == []

    bad_rep = dict(good_rep, status="ABORTED_JOINT_LIMIT_VIOLATION", completed_control_steps=171)
    cls2, _ = mod.classify_phase23p_single_episode_result(
        bad_rep,
        expected_episode_id="p16_nominal_approach_v2_00",
        expected_controller_version=CONTROLLER_VERSION_V2_1,
        diagnostic_mode=True,
        expected_max_control_steps=200,
    )
    assert cls2 == "BLOCKED"


def test_200_step_diagnostic_runs_and_forbids_persistence_and_training() -> None:
    backend = _SyntheticDiagBackend()
    res = run_single_diagnostic_episode(
        episode_id="p16_nominal_approach_v2_00",
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=False,
        training_permitted=0,
        backend=backend,
        controller_version=CONTROLLER_VERSION_V2_1,
        arm_b_manifest_path=DEFAULT_ARM_B_MANIFEST_PATH,
        expected_arm_b_manifest_sha256=ARM_B_MANIFEST_SHA256,
        diagnostic_mode=True,
        max_control_steps=200,
    )
    assert res["status"] == "DIAGNOSTIC_COMPLETED_GRACEFUL"
    assert res["completed_control_steps"] == 200
    assert res["physics_substeps_executed"] == 1000
    assert res["persisted"] is False
    assert res["training_occurred"] is False
    assert res["diagnostic_mode"] is True
    assert res["controller_version"] == CONTROLLER_VERSION_V2_1
    assert res["controller_implementation_sha256"] == CONTROLLER_V2_1_EXPECTED_SHA256
    assert res["diagnostic_summary"]["diagnostic_controller_override_from"] == "probe1_controller_v2"
    assert res["diagnostic_summary"]["min_joint_limit_margin_rad"] is not None
    assert backend.steps_run == 200
    assert backend.shutdown_called is True

    with pytest.raises(PermissionError, match="forbids remote artifact persistence"):
        run_single_diagnostic_episode(
            episode_id="p16_nominal_approach_v2_00",
            owner_authorized=True,
            execution_authorized=1,
            approve_remote_artifact_write=True,
            backend=_SyntheticDiagBackend(),
            controller_version=CONTROLLER_VERSION_V2_1,
            diagnostic_mode=True,
            max_control_steps=200,
        )

    with pytest.raises(PermissionError, match="TRAINING_PERMITTED"):
        run_single_diagnostic_episode(
            episode_id="p16_nominal_approach_v2_00",
            owner_authorized=True,
            execution_authorized=1,
            training_permitted=1,
            backend=_SyntheticDiagBackend(),
            controller_version=CONTROLLER_VERSION_V2_1,
            diagnostic_mode=True,
            max_control_steps=200,
        )


def test_diagnostic_abort_snapshot_and_radial_divergence() -> None:
    res_jlim = run_single_diagnostic_episode(
        episode_id="p16_nominal_approach_v2_00",
        owner_authorized=True,
        execution_authorized=1,
        backend=_SyntheticDiagBackend(abort_step=12),
        controller_version=CONTROLLER_VERSION_V2_1,
        arm_b_manifest_path=DEFAULT_ARM_B_MANIFEST_PATH,
        expected_arm_b_manifest_sha256=ARM_B_MANIFEST_SHA256,
        diagnostic_mode=True,
        max_control_steps=200,
    )
    assert res_jlim["status"] == "ABORTED_JOINT_LIMIT_VIOLATION"
    assert res_jlim["persisted"] is False
    snap = res_jlim["abort_frame_snapshot"]
    assert snap is not None and snap["step_idx"] == 12
    assert snap["offending_position_joints"][0]["joint"] == "panda_joint4"
    assert snap["offending_position_joints"][0]["side"] == "LOWER"

    res_div = run_single_diagnostic_episode(
        episode_id="p16_nominal_approach_v2_00",
        owner_authorized=True,
        execution_authorized=1,
        backend=_SyntheticDiagBackend(radial_diverge_step=15),
        controller_version=CONTROLLER_VERSION_V2_1,
        arm_b_manifest_path=DEFAULT_ARM_B_MANIFEST_PATH,
        expected_arm_b_manifest_sha256=ARM_B_MANIFEST_SHA256,
        diagnostic_mode=True,
        max_control_steps=200,
    )
    assert res_div["status"] == "ABORTED_CONTROLLER_REJECTION"
    assert "radial_divergence_exceeded" in str(res_div["failure_error"])
    assert res_div["persisted"] is False
