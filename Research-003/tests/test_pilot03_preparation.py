"""Regression tests for Post Smoke-10 Pilot-03 preparation:
- Configurable episode horizon propagation (CLI, variation matrix, isolated workers, Modal dry-run)
- Explicit peg-tip geometry & insertion outcome evaluation
- Scientific dataset qualification report (distinct from structural validation)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import modal_sim_app  # noqa: E402
import run_phase043_collection  # noqa: E402
from probe1_3d.data_storage import save_episode_hdf5  # noqa: E402
from probe1_3d.experiment01_protocol import (  # noqa: E402
    Experiment01StepRecord,
    PhysicalContextSpec,
)
from probe1_3d.franka_peginhole_controller import evaluate_episode_outcome  # noqa: E402
from probe1_3d.isaac_live_scene import (  # noqa: E402
    compute_peg_geometry_metrics,
    compute_peg_tip_pos_w,
)
from probe1_3d.scientific_qualification import evaluate_scientific_dataset_qualification  # noqa: E402
from probe1_3d.trajectory_collector import (  # noqa: E402
    DEFAULT_EPISODE_STEPS,
    EpisodeCollectionSpec,
    Experiment01EpisodeBundle,
    build_physical_variation_matrix,
    bundle_to_hdf5_payload,
    validate_episode_steps,
)


def test_episode_horizon_defaults_and_validation() -> None:
    assert DEFAULT_EPISODE_STEPS == 50
    smoke_specs = build_physical_variation_matrix(mode="pilot")[:1]
    assert smoke_specs[0].num_steps == 50

    pilot_250 = build_physical_variation_matrix(mode="pilot", episode_steps=250)
    assert len(pilot_250) == 12
    assert all(sp.num_steps == 250 for sp in pilot_250)

    with pytest.raises(ValueError):
        validate_episode_steps(0)
    with pytest.raises(ValueError):
        validate_episode_steps(-10)
    with pytest.raises(ValueError):
        validate_episode_steps(1001)


def test_isolated_subprocess_receives_configured_episode_steps(tmp_path: Path) -> None:
    specs = build_physical_variation_matrix(mode="pilot", episode_steps=250)[:2]
    captured_cmds: List[List[str]] = []

    def _fake_spawn(
        *,
        cmd: List[str],
        worker_dir: Path,
        scene_hash: str,
        group_specs: List[EpisodeCollectionSpec],
        timeout: float,
        stdout_log: Path,
        stderr_log: Path,
    ) -> Dict[str, Any]:
        captured_cmds.append(list(cmd))
        return {"returncode": 1, "timed_out": False}

    class _Args:
        job_id = "test-pilot03"
        mode = "pilot"
        episode_steps = 250
        output_dir = tmp_path
        physics_only = True
        enable_cameras = False
        accept_nvidia_eula = True
        approve_remote_image_build = False
        approve_existing_image_use = True
        approve_gpu_provisioning = True
        approve_paid_job_execution = True
        approve_remote_artifact_write = True
        approver = "Test"
        eula_accepted_at = "2026-12-18T00:00:00Z"
        eula_version = "NVIDIA-Isaac-Sim-5.1.0-EULA"
        eula_source = "test"
        child_timeout_seconds = 90.0

    tracker = run_phase043_collection.CollectionProgressTracker(job_id="test-pilot03", output_dir=tmp_path)
    run_phase043_collection.run_isolated_pilot_orchestration(
        specs=specs,
        args=_Args(),  # type: ignore[arg-type]
        tracker=tracker,
        spawn_fn=_fake_spawn,
    )
    assert len(captured_cmds) == 2
    for cmd in captured_cmds:
        idx = cmd.index("--episode-steps")
        assert cmd[idx + 1] == "250"


def test_modal_dry_run_and_worker_cmd_propagate_episode_steps(capsys: pytest.CaptureFixture[str]) -> None:
    rc = modal_sim_app.main(
        [
            "--job-id",
            "phase043-modal-smoke-11",
            "--job-kind",
            "phase043_smoke_collection",
            "--pinned-image-id",
            "im-wL9XuJayzChwRHFFcTmd43",
            "--episode-steps",
            "250",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "DRY_RUN_ONLY"
    assert out["episode_steps"] == 250
    assert out["job_config"]["episode_steps"] == 250

    cmd, _, _ = modal_sim_app.build_modal_worker_command(
        job_id="phase043-modal-smoke-11",
        job_kind="phase043_smoke_collection",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="/vol/sim_outputs/datasets/phase043-modal-smoke-11",
        approver_identity="Test",
        eula_accepted_at="2026-12-18T00:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="test",
        episode_steps=250,
    )
    assert "--episode-steps" in cmd
    assert cmd[cmd.index("--episode-steps") + 1] == "250"


def test_peg_tip_geometry_and_insertion_outcome() -> None:
    # Peg rotated 180 deg around X so peg local +Z points world -Z (downward)
    peg_quat = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    peg_center = np.array([0.500, 0.0, 0.045], dtype=np.float32)
    tip = compute_peg_tip_pos_w(peg_center, peg_quat, peg_length_m=0.060)
    assert np.allclose(tip, np.array([0.500, 0.0, 0.015], dtype=np.float32), atol=1e-5)

    geom = compute_peg_geometry_metrics(
        ee_pos_w=np.array([0.500, 0.0, 0.1784], dtype=np.float32),
        peg_pos_w=peg_center,
        peg_quat_wxyz=peg_quat,
        hole_mouth_xyz=(0.50, 0.0, 0.035),
        hole_depth_m=0.035,
        peg_length_m=0.060,
        contact_force_n=np.array([0.0, 0.0, 1.2], dtype=np.float32),
    )
    assert abs(geom["insertion_depth_m"] - 0.020) < 1e-5
    assert geom["radial_alignment_error_m"] < 1e-5

    success, reason, _, _ = evaluate_episode_outcome(
        obj_pos_history=[peg_center],
        hole_center_xyz=(0.50, 0.0, 0.035),
        hole_depth_m=0.035,
        clearance_m=0.00045,
        contact_forces=[np.array([0.0, 0.0, 1.2], dtype=np.float32)],
        peg_tip_pos_history=[tip],
    )
    assert success is True
    assert reason == "insertion_completed"


def test_scientific_qualification_flags_incomplete_approach_only_dataset(tmp_path: Path) -> None:
    ctx = PhysicalContextSpec(
        object_mass_kg=0.35,
        static_friction=0.5,
        dynamic_friction=0.45,
        peg_radius_m=0.010,
        peg_length_m=0.060,
        hole_radius_m=0.01045,
        initial_alignment_offset_m=(0.0, 0.0),
    )
    steps = tuple(
        Experiment01StepRecord(
            timestep=i,
            timestamp_s=0.01 * (i + 1),
            joint_positions_rad=np.zeros(7, dtype=np.float32),
            joint_velocities_rad_s=np.zeros(7, dtype=np.float32),
            ee_pos_m=np.array([0.35 + 0.001 * i, 0.0, 0.35], dtype=np.float32),
            ee_quat_wxyz=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            ee_vel_m_s=np.zeros(3, dtype=np.float32),
            obj_pos_m=np.array([0.35 + 0.001 * i, 0.0, 0.22], dtype=np.float32),
            obj_quat_wxyz=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            obj_lin_vel_m_s=np.zeros(3, dtype=np.float32),
            obj_ang_vel_rad_s=np.zeros(3, dtype=np.float32),
            action_type="joint_pos_target_rad",
            action_values=np.zeros(7, dtype=np.float32),
            action_duration_s=0.01,
            control_hz=100,
            task_stage="approach" if i < 25 else "alignment",
            operational_mode=0 if i < 25 else 1,
            contact_net_force_n=np.zeros(3, dtype=np.float32),
            sensor_availability={"contact_net_force_n": "AVAILABLE"},
        )
        for i in range(50)
    )
    bundle = Experiment01EpisodeBundle(
        episode_id="ep_smoke_0000",
        trajectory_id="traj_smoke_0000",
        simulation_version="test",
        environment_config_hash=ctx.config_hash(),
        random_seed=1,
        physical_context=ctx,
        steps=steps,
        termination_reason="horizon_reached_no_insertion",
        success=False,
    )
    payload = bundle_to_hdf5_payload(bundle, group_id=ctx.config_hash())
    save_episode_hdf5(tmp_path / "ep_smoke_0000.h5", payload)

    report = evaluate_scientific_dataset_qualification(tmp_path)
    assert report["scientifically_qualified"] is False
    assert report["status"] == "SCIENTIFICALLY_INCOMPLETE"
    assert "missing_stage:contact" in report["missing_transitions"]
    assert "missing_stage:insertion" in report["missing_transitions"]
    assert report["usable_causal_windows"]["total"] == 0
