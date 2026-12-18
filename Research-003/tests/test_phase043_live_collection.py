"""Phase 0.4.3 Offline & Mocked-Backend Collection Tests.

These tests verify controller logic, physical parameter application, fail-closed
simulator verification, HDF5 round-trip persistence, detached manifest integrity,
Modal CLI approval gates, and training pipeline integration using a mocked backend.
They do NOT constitute live Isaac Sim physical simulation evidence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from probe1_3d.data_storage import load_observables_only_hdf5, load_privileged_targets_hdf5
from probe1_3d.dynamics_trainer import (
    DynamicsTrainingConfig,
    evaluate_model_with_normalizer,
    train_dynamics_model,
)
from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FrankaPegInHoleController,
    NOMINAL_HOLE_CENTER_XY,
    episode_spec_to_scene_spec,
    evaluate_episode_outcome,
    verify_effective_simulator_config,
)
from probe1_3d.phase03g_qualification import verify_report_against_detached_manifest
from probe1_3d.trajectory_collector import (
    EpisodeCollectionSpec,
    build_physical_variation_matrix,
    collect_franka_peginhole_trajectories,
)
from probe1_3d.world_model_interface import GRUDynamicsPredictor, WorldModelInput

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import modal_sim_app  # noqa: E402
import run_phase043_collection  # noqa: E402


class _MockSimBackend:
    """Deterministic mocked backend for software pipeline testing only."""

    def __init__(self, *, tamper_mass: bool = False) -> None:
        self.tamper_mass = tamper_mass

    def run_episode(self, ep_spec: EpisodeCollectionSpec, scene_spec: Any) -> Dict[str, Any]:
        ctrl = FrankaPegInHoleController()
        ctrl.reset(ep_spec.random_seed)
        q = FRANKA_HOME_Q_RAD.copy() + np.asarray(ep_spec.robot_start_q_offset_rad, dtype=np.float32)
        obj_pos = np.array(scene_spec.peg.init_pos_xyz, dtype=np.float32)
        hole_xyz = (NOMINAL_HOLE_CENTER_XY[0], NOMINAL_HOLE_CENTER_XY[1], scene_spec.hole.hole_depth_m)
        dt = 1.0 / float(ep_spec.control_hz)

        steps = []
        obj_hist = []
        cf_hist = []
        for idx in range(ep_spec.num_steps):
            dx = float(obj_pos[0] - NOMINAL_HOLE_CENTER_XY[0])
            contact = np.array([0.0, 0.0, 2.0 if abs(dx) > 0.002 or idx > 15 else 0.2], dtype=np.float32)
            q_tgt, stage, mode = ctrl.compute_action(
                step_idx=idx,
                num_steps=ep_spec.num_steps,
                q_curr=q,
                peg_tip_pos_m=obj_pos,
                peg_tip_velocity_m_s=np.zeros(3, dtype=np.float32),
                hole_center_xyz=hole_xyz,
                contact_force_n=contact,
                action_scale=ep_spec.action_scale_m_rad,
            )
            # Advance synthetic kinematic state
            dq = (q_tgt - q) / dt
            q = q_tgt
            if abs(dx) < 0.002:
                obj_pos = obj_pos + np.array([0.0, 0.0, -0.0022], dtype=np.float32)
            steps.append(
                {
                    "timestep": idx,
                    "timestamp_s": float((idx + 1) * dt),
                    "joint_positions_rad": q.copy(),
                    "joint_velocities_rad_s": dq.astype(np.float32),
                    "ee_pos_m": np.array([obj_pos[0], obj_pos[1], obj_pos[2] + 0.05], dtype=np.float32),
                    "ee_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    "ee_vel_m_s": np.array([0.0, 0.0, -0.02], dtype=np.float32),
                    "obj_pos_m": obj_pos.copy(),
                    "obj_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    "obj_lin_vel_m_s": np.array([0.0, 0.0, -0.02], dtype=np.float32),
                    "obj_ang_vel_rad_s": np.zeros((3,), dtype=np.float32),
                    "action_type": "joint_pos_target_rad",
                    "action_values": q_tgt.copy(),
                    "task_stage": stage,
                    "operational_mode": mode,
                    "contact_net_force_n": contact,
                    "sensor_availability": {
                        "joint_efforts_nm": "UNAVAILABLE",
                        "contact_net_force_n": "AVAILABLE",
                        "wrench_6d": "NOT_IMPLEMENTED",
                        "tactile_forces": "NOT_IMPLEMENTED",
                        "rgb": "UNAVAILABLE",
                        "depth": "UNAVAILABLE",
                    },
                }
            )
            obj_hist.append(obj_pos.copy())
            cf_hist.append(contact)

        success, term_reason, fail_cat, rec_out = evaluate_episode_outcome(
            obj_pos_history=obj_hist,
            hole_center_xyz=hole_xyz,
            hole_depth_m=scene_spec.hole.hole_depth_m,
            clearance_m=scene_spec.hole.hole_radius_m - scene_spec.peg.radius_m,
            contact_forces=cf_hist,
        )
        eff_cfg = {
            "object_mass_kg": float(scene_spec.peg.mass_kg) + (0.5 if self.tamper_mass else 0.0),
            "static_friction": float(scene_spec.material.static_friction),
            "dynamic_friction": float(scene_spec.material.dynamic_friction),
            "peg_radius_m": float(scene_spec.peg.radius_m),
            "peg_length_m": float(scene_spec.peg.length_m),
            "hole_radius_m": float(scene_spec.hole.hole_radius_m),
            "initial_alignment_offset_m": (
                float(scene_spec.peg.init_pos_xyz[0] - NOMINAL_HOLE_CENTER_XY[0]),
                float(scene_spec.peg.init_pos_xyz[1] - NOMINAL_HOLE_CENTER_XY[1]),
            ),
        }
        return {
            "simulation_version": "mocked_backend_software_test_only",
            "effective_config": eff_cfg,
            "steps": steps,
            "success": success,
            "termination_reason": term_reason,
            "failure_category": fail_cat,
            "recovery_outcome": rec_out,
        }


def test_episode_spec_mapping_and_effective_config_fail_closed() -> None:
    specs = build_physical_variation_matrix(mode="pilot")
    assert len(specs) == 12
    ep = specs[1]  # misaligned configuration
    scene_spec = episode_spec_to_scene_spec(ep, enable_cameras=False)
    assert scene_spec.peg.mass_kg == pytest.approx(ep.physical_context.object_mass_kg)
    assert scene_spec.material.static_friction == pytest.approx(ep.physical_context.static_friction)
    assert scene_spec.peg.init_pos_xyz[0] == pytest.approx(
        NOMINAL_HOLE_CENTER_XY[0] + ep.physical_context.initial_alignment_offset_m[0]
    )

    good_eff = {
        "object_mass_kg": ep.physical_context.object_mass_kg,
        "static_friction": ep.physical_context.static_friction,
        "dynamic_friction": ep.physical_context.dynamic_friction,
        "peg_radius_m": ep.physical_context.peg_radius_m,
        "peg_length_m": ep.physical_context.peg_length_m,
        "hole_radius_m": ep.physical_context.hole_radius_m,
        "initial_alignment_offset_m": ep.physical_context.initial_alignment_offset_m,
    }
    assert verify_effective_simulator_config(ep.physical_context, good_eff)["verified"] is True

    bad_eff = dict(good_eff, static_friction=0.99)
    with pytest.raises(ValueError, match="Effective simulator config mismatch"):
        verify_effective_simulator_config(ep.physical_context, bad_eff)


def test_mocked_pilot_collection_hdf5_manifest_and_trainer_integration(tmp_path: Path) -> None:
    specs = build_physical_variation_matrix(mode="pilot")

    # Fail closed if simulator parameter application mismatches
    with pytest.raises(ValueError, match="Effective simulator config mismatch"):
        collect_franka_peginhole_trajectories(
            specs[:1],
            output_dir=tmp_path / "tampered",
            execute_live=True,
            nvidia_eula_accepted=True,
            sim_backend=_MockSimBackend(tamper_mass=True),
        )

    out_dir = tmp_path / "pilot_out"
    res = collect_franka_peginhole_trajectories(
        specs,
        output_dir=out_dir,
        execute_live=True,
        nvidia_eula_accepted=True,
        sim_backend=_MockSimBackend(),
    )
    assert len(res["episodes"]) == 12
    assert res["quality_report"].passed is True
    assert any(ep.success for ep in res["episodes"])
    assert any(not ep.success for ep in res["episodes"])

    # Verify HDF5 round-trip & unavailable sensors remain un-fabricated
    first_h5 = res["episode_manifest_records"][0]["hdf5_path"]
    obs_loaded = load_observables_only_hdf5(first_h5)
    priv_loaded = load_privileged_targets_hdf5(first_h5)
    assert obs_loaded["observables"]["joint_positions_rad"].shape == (10, 7)
    assert obs_loaded["observables"]["control_subactions"].shape == (10, 5, 7)
    assert priv_loaded["obj_pos_m"].shape == (10, 3)
    assert res["episodes"][0].steps[0].wrench_6d is None
    assert res["episodes"][0].steps[0].sensor_availability["wrench_6d"] == "NOT_IMPLEMENTED"

    # Verify detached manifest SHA-256
    ver = verify_report_against_detached_manifest(
        report_path=Path(res["manifest_path"]),
        manifest_path=Path(res["manifest_sidecar_path"]),
    )
    assert ver.status == "PASS"

    # Build windows from collected episodes and run dynamics_trainer end-to-end
    obs_list, act_list, tgt_list = [], [], []
    for ep in res["episodes"]:
        q_arr = np.stack([s.joint_positions_rad for s in ep.steps], axis=0)
        act_arr = np.stack([s.action_values for s in ep.steps], axis=0)
        obj_arr = np.stack([s.obj_pos_m for s in ep.steps], axis=0)
        obs_list.append(q_arr[0:3])
        act_list.append(act_arr[3:7])
        tgt_list.append(obj_arr[3:7])

    tr_in = WorldModelInput(obs_history=np.stack(obs_list[:8]), actions=np.stack(act_list[:8]))
    tr_tgt = np.stack(tgt_list[:8])
    va_in = WorldModelInput(obs_history=np.stack(obs_list[8:10]), actions=np.stack(act_list[8:10]))
    va_tgt = np.stack(tgt_list[8:10])
    te_in = WorldModelInput(obs_history=np.stack(obs_list[10:12]), actions=np.stack(act_list[10:12]))
    te_tgt = np.stack(tgt_list[10:12])

    gru = GRUDynamicsPredictor(obs_dim=7, action_dim=7, state_dim=3, hidden_dim=32, seed=42)
    cfg = DynamicsTrainingConfig(experiment_id="exp01_mocked_smoke", model_name="GRUDynamicsPredictor", epochs=5, batch_size=4)
    train_res = train_dynamics_model(
        gru,
        train_input=tr_in,
        train_targets=tr_tgt,
        val_input=va_in,
        val_targets=va_tgt,
        cfg=cfg,
        checkpoint_dir=tmp_path / "gru_ckpt",
    )
    eval_metrics = evaluate_model_with_normalizer(
        gru, test_input=te_in, test_targets=te_tgt, normalizer=train_res["normalizer"]
    )
    assert np.isfinite(eval_metrics["overall_state_mse"])


def test_modal_and_collection_cli_dry_run_and_approval_gates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_dry = modal_sim_app.main(
        ["--job-id", "p043-dry", "--job-kind", "phase043_smoke_collection", "--max-duration-seconds", "900"]
    )
    assert rc_dry == 0
    out_dry = json.loads(capsys.readouterr().out)
    assert out_dry["dry_run"] is True
    assert out_dry["job_config"]["job_kind"] == "phase043_smoke_collection"

    rc_runner_dry = run_phase043_collection.main(["--mode", "smoke", "--output-dir", str(tmp_path)])
    assert rc_runner_dry == 0
    assert json.loads(capsys.readouterr().out)["status"] == "DRY_RUN"

    rc_blocked = run_phase043_collection.main(["--mode", "smoke", "--execute", "--output-dir", str(tmp_path)])
    assert rc_blocked == 1
    assert json.loads(capsys.readouterr().out)["status"] == "BLOCKED"
