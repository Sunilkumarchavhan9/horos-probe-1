"""Regression tests for 100 Hz -> 20 Hz causal 5:1 temporal aggregation in EXP-001 HDF5 serialization."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import validate_probe1_dataset as val_cli  # noqa: E402
from probe1_3d.data_storage import save_episode_hdf5  # noqa: E402
from probe1_3d.experiment01_protocol import Experiment01StepRecord, PhysicalContextSpec  # noqa: E402
from probe1_3d.phase03g_qualification import write_detached_sha256_manifest  # noqa: E402
from probe1_3d.probe1_data_adapter import load_hdf5_episode_for_probe1  # noqa: E402
from probe1_3d.trajectory_collector import Experiment01EpisodeBundle, bundle_to_hdf5_payload  # noqa: E402


def _make_100hz_bundle(
    ep_id: str,
    *,
    num_steps: int = 50,
    with_contact_at_step: Optional[int] = None,
    include_forces: bool = True,
    q_offset: float = 0.0,
) -> Experiment01EpisodeBundle:
    ctx = PhysicalContextSpec(0.35, 0.50, 0.45, 0.010, 0.060, 0.01045, (0.0, 0.0))
    steps: List[Experiment01StepRecord] = []
    for t in range(num_steps):
        cf: Optional[np.ndarray]
        if not include_forces:
            cf = None
        elif with_contact_at_step is not None and t == with_contact_at_step:
            cf = np.array([0.0, 0.0, 2.5], dtype=np.float32)
        else:
            cf = np.zeros(3, dtype=np.float32)
        steps.append(
            Experiment01StepRecord(
                timestep=t,
                timestamp_s=float((t + 1) * 0.01),
                joint_positions_rad=np.full(7, q_offset + 0.01 * t, dtype=np.float32),
                joint_velocities_rad_s=np.full(7, 0.1, dtype=np.float32),
                ee_pos_m=np.array([0.5, 0.0, 0.2 - 0.001 * t], dtype=np.float32),
                ee_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                ee_vel_m_s=np.array([0.0, 0.0, -0.1], dtype=np.float32),
                obj_pos_m=np.array([0.5, 0.0, 0.1 - 0.001 * t], dtype=np.float32),
                obj_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                obj_lin_vel_m_s=np.array([0.0, 0.0, -0.1], dtype=np.float32),
                obj_ang_vel_rad_s=np.zeros(3, dtype=np.float32),
                action_type="joint_pos_target_rad",
                action_values=np.full(7, float(t), dtype=np.float32),
                action_duration_s=0.01,
                control_hz=100,
                task_stage="approach" if t < 25 else "contact",
                operational_mode=0 if t < 25 else 2,
                joint_efforts_nm=None,
                contact_net_force_n=cf,
                wrench_6d=None,
                tactile_forces=None,
                sensor_availability={"contact_net_force_n": "AVAILABLE" if cf is not None else "UNAVAILABLE"},
            )
        )
    return Experiment01EpisodeBundle(
        episode_id=ep_id,
        trajectory_id=f"traj_{ep_id}",
        simulation_version="isaacsim=5.1.0;isaaclab=2.3.2",
        environment_config_hash=ctx.config_hash(),
        random_seed=3402026,
        physical_context=ctx,
        steps=tuple(steps),
        termination_reason="horizon_complete",
        success=True,
    )


def test_100hz_to_20hz_causal_aggregation_and_validator_pass(tmp_path: Path) -> None:
    bundle = _make_100hz_bundle("ep_100hz_00", num_steps=50, with_contact_at_step=2)
    payload = bundle_to_hdf5_payload(bundle, group_id=bundle.environment_config_hash)

    assert payload.observables["timestamps_s"].shape == (10,)
    assert np.allclose(np.diff(payload.observables["timestamps_s"]), 0.05, atol=1e-6)
    assert payload.observables["control_subactions"].shape == (10, 5, 7)
    # Window 0 covers steps 0..4; end_idx=4 -> q=0.04, action_values=4.0, subactions[0]=[0,1,2,3,4]
    assert np.allclose(payload.observables["joint_positions_rad"][0], 0.04)
    assert np.allclose(payload.observables["action_values"][0], 4.0)
    assert np.allclose(payload.observables["control_subactions"][0, :, 0], [0.0, 1.0, 2.0, 3.0, 4.0])
    # Contact at step 2 triggers contact_events[0] == 1 even though step 4 has 0 force
    assert int(payload.privileged_targets["contact_events"][0]) == 1
    assert int(payload.privileged_targets["contact_events"][1]) == 0
    assert payload.camera_calibration["aggregation_policy"] == "causal_window_end_5_to_1"
    assert payload.camera_calibration["incomplete_final_window"] is False

    ep_dir = tmp_path / "episodes"
    h5_path = ep_dir / "ep_100hz_00.h5"
    save_episode_hdf5(h5_path, payload)

    loaded = load_hdf5_episode_for_probe1(h5_path, context_spec=bundle.physical_context, require_context=True)
    assert loaded.states_37d.shape == (10, 37)
    assert loaded.actions.shape == (10, 7)
    assert loaded.contact_events is not None and int(loaded.contact_events[0]) == 1

    # Add 2 additional distinct physical configs so split_episodes_by_config has >= 3 configs
    extra_eps = []
    for k, m in enumerate((0.40, 0.45), start=1):
        b_k = _make_100hz_bundle(f"ep_100hz_0{k}", num_steps=50, q_offset=0.05 * k)
        ctx_k = PhysicalContextSpec(m, 0.50, 0.45, 0.010, 0.060, 0.01045, (0.0, 0.0))
        b_k = Experiment01EpisodeBundle(
            **{**b_k.__dict__, "physical_context": ctx_k, "environment_config_hash": ctx_k.config_hash()}
        )
        save_episode_hdf5(ep_dir / f"ep_100hz_0{k}.h5", bundle_to_hdf5_payload(b_k, group_id=ctx_k.config_hash()))
        extra_eps.append(f"ep_100hz_0{k}")

    all_ids = ["ep_100hz_00", *extra_eps]
    manifest_path = tmp_path / "collection_manifest.json"
    sidecar_path = tmp_path / "collection_manifest.manifest.json"
    manifest_obj = {
        "quality_report": {"passed": True},
        "config_verifications": [{"episode_id": eid, "verified": True} for eid in all_ids],
        "episodes": [{"episode_id": eid, "termination_reason": "horizon_complete", "episode_outcome": "success"} for eid in all_ids],
    }
    manifest_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    write_detached_sha256_manifest(report_path=manifest_path, manifest_path=sidecar_path)

    val_res = val_cli.validate_dataset_directory(
        ep_dir, require_manifest=True, manifest_path=manifest_path
    )
    assert val_res["valid"] is True, val_res["errors"]
    assert val_res["manifest_audit"]["sha256_verified"] is True


def test_causal_independence_incomplete_window_and_timestamp_corruption(tmp_path: Path) -> None:
    # Causal independence: changing step 5..49 does not alter window 0 (steps 0..4)
    b1 = _make_100hz_bundle("ep_c1", num_steps=50)
    steps_mut = list(b1.steps)
    steps_mut[5] = Experiment01StepRecord(
        **{**steps_mut[5].__dict__, "joint_positions_rad": np.full(7, 99.0, dtype=np.float32)}
    )
    b2 = Experiment01EpisodeBundle(**{**b1.__dict__, "steps": tuple(steps_mut)})
    p1 = bundle_to_hdf5_payload(b1, group_id=b1.environment_config_hash)
    p2 = bundle_to_hdf5_payload(b2, group_id=b2.environment_config_hash)
    assert np.allclose(p1.observables["joint_positions_rad"][0], p2.observables["joint_positions_rad"][0])

    # Incomplete final window (52 steps -> 10 obs + 2 trailing preserved explicitly)
    b_rem = _make_100hz_bundle("ep_rem", num_steps=52, include_forces=False)
    p_rem = bundle_to_hdf5_payload(b_rem, group_id=b_rem.environment_config_hash)
    assert p_rem.observables["timestamps_s"].shape == (10,)
    assert p_rem.observables["trailing_control_actions_100hz"].shape == (2, 7)
    assert p_rem.observables["trailing_timestamps_100hz"].shape == (2,)
    assert p_rem.camera_calibration["incomplete_final_window"] is True
    assert p_rem.camera_calibration["num_trailing_control_steps"] == 2
    assert "contact_net_force_n" not in p_rem.privileged_targets

    # Genuine timestamp corruption fails loader
    h5_bad = tmp_path / "corrupt.h5"
    save_episode_hdf5(h5_bad, p1)
    with h5py.File(h5_bad, "a") as f:
        ts = f["observables/timestamps_s"][:]
        ts[3] += 0.02
        f["observables/timestamps_s"][:] = ts
    with pytest.raises(ValueError, match="Timestamp misalignment"):
        load_hdf5_episode_for_probe1(h5_bad)
