"""Regression tests for Phase 2.3AC.1 controller v2 dispatch, provenance, and Arm B manifest."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from probe1_world_model.phase21_episode_collector import (
    CONTROLLER_V1_COMMIT,
    CONTROLLER_V2_COMMIT,
    CONTROLLER_VERSION_V1,
    CONTROLLER_VERSION_V2,
    resolve_controller_provenance,
)


def _load_modal_sim_app():
    app_path = Path(__file__).resolve().parents[1] / "scripts" / "modal_sim_app.py"
    spec = importlib.util.spec_from_file_location("modal_sim_app_p23ac1", app_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_controller_provenance_exact_commits_and_stable_sha256() -> None:
    p1 = resolve_controller_provenance(CONTROLLER_VERSION_V1)
    p2 = resolve_controller_provenance(CONTROLLER_VERSION_V2)

    assert p1["controller_commit"] == CONTROLLER_V1_COMMIT
    assert p1["controller_source_path"].endswith("franka_peginhole_controller.py")
    assert len(p1["controller_implementation_sha256"]) == 64

    assert p2["controller_commit"] == CONTROLLER_V2_COMMIT
    assert p2["controller_commit"] != p1["controller_commit"]
    assert p2["controller_source_path"].endswith("franka_peginhole_controller_v2.py")
    assert len(p2["controller_implementation_sha256"]) == 64
    assert p2["controller_implementation_sha256"] != p1["controller_implementation_sha256"]

    # Stability check
    assert resolve_controller_provenance(CONTROLLER_VERSION_V2) == p2

    with pytest.raises(ValueError, match="Unsupported controller_version"):
        resolve_controller_provenance("probe1_controller_v99")


def test_modal_dispatch_propagates_controller_version_and_rejects_unknown() -> None:
    app_mod = _load_modal_sim_app()

    # Default v1
    cmd_v1, _, _ = app_mod.build_modal_worker_command(
        job_id="j1",
        job_kind="phase23p_single_episode",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="/vol/sim_outputs/datasets/p16_nominal_approach_01",
        approver_identity="owner",
        eula_accepted_at="2026-12-29T00:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        episode_id="p16_nominal_approach_01",
    )
    idx_v1 = cmd_v1.index("--controller-version")
    assert cmd_v1[idx_v1 + 1] == "probe1_controller_v1"

    # Explicit v2
    cmd_v2, rep_file_v2, _ = app_mod.build_modal_worker_command(
        job_id="j2",
        job_kind="phase23p_single_episode",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="/vol/sim_outputs/datasets/p16_nominal_approach_v2_00",
        approver_identity="owner",
        eula_accepted_at="2026-12-29T00:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        episode_id="p16_nominal_approach_v2_00",
        controller_version="probe1_controller_v2",
    )
    idx_v2 = cmd_v2.index("--controller-version")
    assert cmd_v2[idx_v2 + 1] == "probe1_controller_v2"
    assert rep_file_v2 == "p16_nominal_approach_v2_00.json"

    with pytest.raises(ValueError, match="Unsupported controller_version"):
        app_mod.build_modal_worker_command(
            job_id="j3",
            job_kind="phase23p_single_episode",
            isaaclab_repo="/opt/IsaacLab",
            output_dir="",
            approver_identity="owner",
            eula_accepted_at="2026-12-29T00:00:00Z",
            eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
            eula_source="cli_explicit_flag",
            episode_id="p16_nominal_approach_v2_00",
            controller_version="bad_version",
        )

    # Classifier enforces expected_controller_version strictly.
    fake_rep = {
        "status": "EPISODE_COLLECTED_GRACEFUL",
        "episode_id": "p16_nominal_approach_v2_00",
        "controller_version": "probe1_controller_v1",
        "training_occurred": False,
        "completed_control_steps": 400,
        "physics_substeps_executed": 2000,
        "observation_frame_count": 80,
        "validation": {"qualified": True},
    }
    cls, errs = app_mod.classify_phase23p_single_episode_result(
        fake_rep,
        expected_episode_id="p16_nominal_approach_v2_00",
        expected_controller_version="probe1_controller_v2",
    )
    assert cls == "BLOCKED"
    assert any("controller_version" in e for e in errs)


def test_arm_b_manifest_isolated_and_matches_baseline_physics() -> None:
    root = Path(__file__).resolve().parents[1]
    arm_b_path = root / "reports" / "phase2_3" / "phase23ac_arm_b_manifest.json"
    base_path = root / "reports" / "phase1_6" / "pilot_plan_manifest.json"

    arm_b = json.loads(arm_b_path.read_text(encoding="utf-8"))
    base_manifest = json.loads(base_path.read_text(encoding="utf-8"))
    ep01 = next(e for e in base_manifest["episodes"] if e["episode_id"] == "p16_nominal_approach_01")
    ep_b = arm_b["arm_b_episode"]

    assert arm_b["frozen_canonical_manifest_modified"] is False
    assert ep_b["episode_id"] not in ("p16_nominal_approach_00", "p16_nominal_approach_01")
    assert "p16_nominal_approach_v2_00" in ep_b["output_path"]
    for key in ("peg_mass_kg", "static_friction", "dynamic_friction", "hole_offset_xy_m", "seed", "horizon_steps", "control_hz", "obs_hz", "physics_dt_s", "decimation"):
        assert ep_b[key] == ep01[key], f"Mismatch for {key}"

    p2 = resolve_controller_provenance(CONTROLLER_VERSION_V2)
    assert ep_b["controller_commit"] == p2["controller_commit"]
    assert ep_b["controller_implementation_sha256"] == p2["controller_implementation_sha256"]
