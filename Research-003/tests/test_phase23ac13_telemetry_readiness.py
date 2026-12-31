"""Phase 2.3AC.13 — Live V2.1 telemetry characterization readiness tests (strictly offline)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from probe1_world_model.phase21_episode_collector import (
    CONTROLLER_VERSION_V2_1,
    IsaacLabFrankaBackend,
)
from probe1_world_model.phase23ac8_qualification_spec import (
    FullEpisodeQualificationSpec,
    validate_qualification_thresholds,
)
from probe1_world_model.phase23p_single_episode_collector import (
    DEFAULT_ARM_B_MANIFEST_PATH,
    run_single_diagnostic_episode,
)
from test_phase23ac12_real_telemetry_integration import _make_mock_runtime

REPO_ROOT = Path(__file__).resolve().parents[2]
AC13_CONFIG_PATH = REPO_ROOT / "Research-003" / "configs" / "phase23ac13_v21_telemetry_01.json"


def _make_mock_v21_frame(step_idx: int) -> Dict[str, Any]:
    substeps = 5
    base_sim = step_idx * substeps
    substep_samples = [
        {
            "substep_idx": i,
            "simulation_step": base_sim + i + 1,
            "timestamp_ns": (base_sim + i + 1) * 2_000_000,
            "dt_s": 0.002,
            "contact_force_n": [0.5, 0.0, 2.0],
            "contact_force_norm_n": 2.061553,
            "per_filter_vectors_n": [[0.5, 0.0, 2.0]],
            "per_filter_norms_n": [2.061553],
            "filter_names": ["hole_wall_0"],
            "source": "force_matrix_w",
            "coordinate_frame": "world",
            "units": "N",
            "status": "AVAILABLE",
        }
        for i in range(substeps)
    ]
    return {
        "q_rad": [0.0, -0.3, 0.0, -2.0, 0.0, 1.7, 0.7],
        "dq_rad_s": [0.0] * 7,
        "q_target_rad": [0.0, -0.3, 0.0, -2.0, 0.0, 1.7, 0.7],
        "applied_torque_nm": [0.0] * 7,
        "computed_torque_nm": [0.0] * 7,
        "task_stage": "approach",
        "operational_mode": "guarded_approach",
        "controller_state": "NOMINAL",
        "target_altitude_m": 0.08,
        "post_step_altitude_error_m": 0.002,
        "altitude_target_timestamp_ns": base_sim * 2_000_000,
        "altitude_measurement_timestamp_ns": (base_sim + substeps) * 2_000_000,
        "timestamp_ns": (base_sim + substeps) * 2_000_000,
        "dt_s": 0.01,
        "simulation_step": base_sim + substeps,
        "peg_tip_pos_m": [0.0, 0.0, 0.078],
        "peg_tip_velocity_m_s": [0.0, 0.0, -0.01],
        "peg_tip_lateral_speed_m_s": 0.0,
        "peg_tip_axial_velocity_m_s": -0.01,
        "peg_root_quat_wxyz": [0.0, 1.0, 0.0, 0.0],
        "peg_axis_z_world": [0.0, 0.0, -1.0],
        "peg_pointing_down_in_world": True,
        "peg_axis_error_rad": 0.0,
        "radial_alignment_error_m": 0.0001,
        "insertion_depth_m": 0.0,
        "contact_force_n": [0.5, 0.0, 2.0],
        "controller_input_contact_force_n": [0.5, 0.0, 2.0],
        "substep_contact_forces": substep_samples,
    }


class _MockAc13Backend:
    def __init__(self, **_: Any) -> None:
        self.started = False
        self.closed = False

    def startup(self) -> Dict[str, Any]:
        self.started = True
        return {"configured_scene_params": {"physics_hz": 500, "control_hz": 100}}

    def reset_episode(self, **_: Any) -> Dict[str, Any]:
        return {
            "initial_q_rad": [0.0, -0.3, 0.0, -2.0, 0.0, 1.7, 0.7],
            "initial_dq_rad_s": [0.0] * 7,
            "scene_integrity_pre": {"passed": True},
        }

    def step_control(self, *, step_idx: int, substeps: int = 5, **_: Any) -> Dict[str, Any]:
        frame = _make_mock_v21_frame(step_idx)
        return {"frame": frame, "substeps_executed": substeps}

    def capture_scene_integrity(self) -> Dict[str, Any]:
        return {"passed": True}

    def shutdown(self) -> Dict[str, Any]:
        self.closed = True
        return {"graceful": True, "shutdown_mode": "graceful"}


def test_impulse_and_peak_force_fields_are_distinct_and_unapproved() -> None:
    spec = FullEpisodeQualificationSpec()
    assert not hasattr(spec, "proposed_max_allowed_contact_force_impulse_n")
    assert spec.proposed_max_allowed_peak_contact_force_n == 50.0
    assert spec.proposed_max_allowed_force_impulse_ns is None
    assert spec.max_allowed_peak_contact_force_n is None
    assert spec.max_allowed_force_impulse_ns is None

    summary = spec.proposed_thresholds_summary()
    assert "proposed_impulse_ceiling_n" not in summary["max_allowed_contact_force_n"]
    assert summary["max_allowed_peak_contact_force_n"]["unit"] == "N"
    assert summary["max_allowed_peak_contact_force_n"]["proposed_value"] == 50.0
    assert summary["max_allowed_peak_contact_force_n"]["status"] == "REQUIRES_OWNER_APPROVAL"
    assert summary["max_allowed_force_impulse_ns"]["unit"] == "N*s"
    assert summary["max_allowed_force_impulse_ns"]["proposed_value"] is None
    assert summary["max_allowed_force_impulse_ns"]["status"] == "REQUIRES_OWNER_APPROVAL"

    pending = spec.owner_approval_pending_thresholds()
    assert len(pending) == 7
    assert "max_allowed_peak_contact_force_n" in pending
    assert "max_allowed_force_impulse_ns" in pending

    assert validate_qualification_thresholds(spec)["valid"] is True


def test_proposed_force_impulse_rejects_non_positive_values() -> None:
    bad = FullEpisodeQualificationSpec(proposed_max_allowed_force_impulse_ns=-1.0)
    res = validate_qualification_thresholds(bad)
    assert res["valid"] is False
    assert any("proposed_max_allowed_force_impulse_ns" in e for e in res["errors"])


def test_ac13_diagnostic_config_matches_hashes_and_strict_boundaries() -> None:
    cfg = json.loads(AC13_CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["experiment_id"] == "phase23ac13-v21-telemetry-01"
    assert cfg["controller_version"] == "probe1_controller_v2_1"
    assert cfg["max_control_steps"] == 200
    assert cfg["substeps_per_control"] == 5
    assert cfg["expected_physics_substeps"] == 1000
    assert cfg["physics_hz"] == 500
    assert cfg["control_hz"] == 100
    assert cfg["diagnostic_mode"] is True
    assert cfg["retries"] == 0
    assert cfg["training_permitted"] == 0
    assert cfg["execution_authorized"] == 0
    assert cfg["persistence_enabled"] == 0
    assert cfg["approve_remote_artifact_write"] is False
    assert cfg["dataset_writes_enabled"] is False
    assert cfg["promote_to_qualified_dataset"] is False

    ctrl_path = REPO_ROOT / cfg["controller_source_path"]
    assert hashlib.sha256(ctrl_path.read_bytes()).hexdigest() == cfg["controller_implementation_sha256"]

    manifest_path = REPO_ROOT / cfg["arm_b_manifest_path"]
    assert manifest_path.resolve() == DEFAULT_ARM_B_MANIFEST_PATH.resolve()
    manifest_bytes = manifest_path.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(manifest_bytes).hexdigest() == cfg["expected_arm_b_manifest_sha256"]


def test_mocked_200_step_ac13_diagnostic_cannot_qualify_dataset() -> None:
    cfg = json.loads(AC13_CONFIG_PATH.read_text(encoding="utf-8"))
    rt = _make_mock_runtime()
    backend = IsaacLabFrankaBackend(
        headless=True,
        enable_cameras=False,
        controller_version=CONTROLLER_VERSION_V2_1,
        runtime_hooks={"create_runtime": rt["create_runtime"]},
    )
    res = run_single_diagnostic_episode(
        episode_id=cfg["episode_id"],
        owner_authorized=True,
        execution_authorized=1,
        approve_remote_artifact_write=False,
        controller_version=cfg["controller_version"],
        arm_b_manifest_path=REPO_ROOT / cfg["arm_b_manifest_path"],
        expected_arm_b_manifest_sha256=cfg["expected_arm_b_manifest_sha256"],
        diagnostic_mode=True,
        max_control_steps=200,
        backend=backend,
    )
    assert res["status"] == "DIAGNOSTIC_COMPLETED_GRACEFUL"
    assert res["completed_control_steps"] == 200
    assert res["physics_substeps_executed"] == 1000
    assert res["diagnostic_mode"] is True
    assert res["persisted"] is False
    assert res["training_occurred"] is False

    qual = res["qualification_evaluation"]
    assert qual["verdict"] != "QUALIFIED"
    assert set(FullEpisodeQualificationSpec().owner_approval_pending_thresholds()).issubset(
        set(qual["owner_approval_pending"])
    )
