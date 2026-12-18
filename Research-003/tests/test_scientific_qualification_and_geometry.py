"""Comprehensive tests for scientific qualification profiles, real contact validation,
and peg-tip quaternion/geometry conventions.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.data_storage import save_episode_hdf5  # noqa: E402
from probe1_3d.experiment01_protocol import (  # noqa: E402
    Experiment01StepRecord,
    PhysicalContextSpec,
)
from probe1_3d.isaac_live_scene import (  # noqa: E402
    compute_peg_geometry_metrics,
    compute_peg_tip_pos_w,
)
from probe1_3d.scientific_qualification import evaluate_scientific_dataset_qualification  # noqa: E402
from probe1_3d.trajectory_collector import (  # noqa: E402
    Experiment01EpisodeBundle,
    bundle_to_hdf5_payload,
)


def _write_synthetic_episode(
    out_dir: Path,
    *,
    ep_idx: int,
    mass_kg: float,
    num_ctrl_steps: int = 120,
    include_contact_mode: bool = True,
    include_insertion_mode: bool = True,
    include_recovery_mode: bool = False,
    contact_force_val: float = 1.5,
    sensor_available: bool = True,
    success: bool = True,
    termination_reason: str = "insertion_completed",
    recovery_outcome: Optional[str] = None,
    inserted_tip_z_m: float = 0.015,
) -> None:
    ctx = PhysicalContextSpec(
        object_mass_kg=mass_kg,
        static_friction=0.5,
        dynamic_friction=0.45,
        peg_radius_m=0.010,
        peg_length_m=0.060,
        hole_radius_m=0.01045,
        initial_alignment_offset_m=(0.0, 0.0),
    )
    # Downward peg quat: 180 deg around X -> peg center at tip_z + 0.030
    down_quat = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    steps = []
    for i in range(num_ctrl_steps):
        if i < 30:
            stage, mode = "approach", 0
            cf = np.zeros(3, dtype=np.float32)
            tip_z = 0.200
        elif i < 60:
            stage, mode = "alignment", 1
            cf = np.zeros(3, dtype=np.float32)
            tip_z = 0.080
        elif i < 90:
            if include_recovery_mode:
                stage, mode = "recovery", 4
            elif include_contact_mode:
                stage, mode = "contact", 2
            else:
                stage, mode = "alignment", 1
            cf = np.array([0.0, 0.0, contact_force_val], dtype=np.float32)
            tip_z = 0.035
        else:
            if include_recovery_mode:
                stage, mode = "recovery", 4
            elif include_insertion_mode:
                stage, mode = "insertion", 3
            else:
                stage, mode = "alignment", 1
            cf = np.array([0.0, 0.0, contact_force_val], dtype=np.float32)
            tip_z = inserted_tip_z_m

        avail = {"contact_net_force_n": "AVAILABLE" if sensor_available else "UNAVAILABLE"}
        steps.append(
            Experiment01StepRecord(
                timestep=i,
                timestamp_s=0.01 * (i + 1),
                joint_positions_rad=np.full(7, 0.01 * ep_idx, dtype=np.float32),
                joint_velocities_rad_s=np.zeros(7, dtype=np.float32),
                ee_pos_m=np.array([0.50, 0.0, tip_z + 0.1634], dtype=np.float32),
                ee_quat_wxyz=down_quat,
                ee_vel_m_s=np.zeros(3, dtype=np.float32),
                obj_pos_m=np.array([0.50, 0.0, tip_z + 0.030], dtype=np.float32),
                obj_quat_wxyz=down_quat,
                obj_lin_vel_m_s=np.zeros(3, dtype=np.float32),
                obj_ang_vel_rad_s=np.zeros(3, dtype=np.float32),
                action_type="joint_pos_target_rad",
                action_values=np.zeros(7, dtype=np.float32),
                action_duration_s=0.01,
                control_hz=100,
                task_stage=stage,
                operational_mode=mode,
                contact_net_force_n=cf if sensor_available else None,
                sensor_availability=avail,
            )
        )
    bundle = Experiment01EpisodeBundle(
        episode_id=f"ep_test_{ep_idx:04d}",
        trajectory_id=f"traj_test_{ep_idx:04d}",
        simulation_version="test",
        environment_config_hash=ctx.config_hash(),
        random_seed=ep_idx + 1,
        physical_context=ctx,
        steps=tuple(steps),
        termination_reason=termination_reason,
        success=success,
        recovery_outcome=recovery_outcome,
    )
    payload = bundle_to_hdf5_payload(bundle, group_id=ctx.config_hash())
    save_episode_hdf5(out_dir / f"ep_test_{ep_idx:04d}.h5", payload)
    manifest_path = out_dir / "collection_manifest.json"
    if manifest_path.exists():
        m_obj: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        m_obj = {"episodes": []}
    m_obj["episodes"].append(
        {
            "episode_id": bundle.episode_id,
            "episode_outcome": "SUCCESS" if success else "FAILED",
            "termination_reason": termination_reason,
            "recovery_outcome": recovery_outcome,
        }
    )
    manifest_path.write_text(json.dumps(m_obj, indent=2), encoding="utf-8")


def _populate_6_config_dataset(out_dir: Path, **ep_kwargs: object) -> None:
    masses = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
    for idx, m in enumerate(masses):
        _write_synthetic_episode(out_dir, ep_idx=idx, mass_kg=m, **ep_kwargs)  # type: ignore[arg-type]


def test_insertion_qualified_dataset_is_not_recovery_qualified(tmp_path: Path) -> None:
    _populate_6_config_dataset(tmp_path, include_recovery_mode=False, recovery_outcome=None)
    rep = evaluate_scientific_dataset_qualification(tmp_path, min_episodes_for_qualification=6)
    assert rep["insertion_model_qualified"] is True
    assert rep["recovery_model_qualified"] is False
    assert rep["scientifically_qualified"] is True
    assert rep["usable_causal_windows"]["train"] > 0
    assert rep["usable_causal_windows"]["val"] > 0
    assert rep["peg_tip_insertion_depth_m"]["max_across_episodes"] > 0.015


def test_recovery_qualified_dataset_is_not_insertion_qualified(tmp_path: Path) -> None:
    _populate_6_config_dataset(
        tmp_path,
        include_contact_mode=False,
        include_insertion_mode=False,
        include_recovery_mode=True,
        contact_force_val=30.0,
        success=False,
        termination_reason="high_contact_jam",
        recovery_outcome="retraction_attempted",
        inserted_tip_z_m=0.050,
    )
    rep = evaluate_scientific_dataset_qualification(tmp_path, min_episodes_for_qualification=6)
    assert rep["recovery_model_qualified"] is True
    assert rep["insertion_model_qualified"] is False


def test_zero_contact_dataset_fails_contact_validation(tmp_path: Path) -> None:
    _populate_6_config_dataset(
        tmp_path,
        include_contact_mode=False,
        contact_force_val=0.0,
    )
    rep = evaluate_scientific_dataset_qualification(tmp_path, min_episodes_for_qualification=6)
    assert rep["insertion_model_qualified"] is False
    assert rep["contact_validation"]["real_contact_episodes"] == 0
    assert "missing_real_contact" in rep["insertion_qualification"]["missing_requirements"]


def test_false_controller_contact_without_measured_force_is_flagged(tmp_path: Path) -> None:
    _populate_6_config_dataset(
        tmp_path,
        include_contact_mode=True,
        contact_force_val=0.0,
    )
    rep = evaluate_scientific_dataset_qualification(tmp_path, min_episodes_for_qualification=6)
    assert rep["insertion_model_qualified"] is False
    assert len(rep["contact_validation"]["false_controller_contact_episodes"]) == 6
    assert "false_controller_contact_without_measured_force" in rep["missing_transitions"]


def test_measured_contact_without_controller_transition_is_flagged(tmp_path: Path) -> None:
    _populate_6_config_dataset(
        tmp_path,
        include_contact_mode=False,
        include_insertion_mode=False,
        include_recovery_mode=False,
        contact_force_val=2.0,
    )
    rep = evaluate_scientific_dataset_qualification(tmp_path, min_episodes_for_qualification=6)
    assert rep["insertion_model_qualified"] is False
    assert len(rep["contact_validation"]["measured_contact_without_transition_episodes"]) == 6
    assert "measured_contact_without_controller_transition" in rep["missing_transitions"]


def test_unavailable_contact_sensor_data_is_flagged(tmp_path: Path) -> None:
    _populate_6_config_dataset(
        tmp_path,
        sensor_available=False,
    )
    rep = evaluate_scientific_dataset_qualification(tmp_path, min_episodes_for_qualification=6)
    assert rep["insertion_model_qualified"] is False
    assert rep["contact_sensor_availability"]["all_available"] is False
    assert len(rep["contact_validation"]["invalid_or_missing_contact_episodes"]) == 6


def test_peg_tip_orientations_upright_downward_and_rotated() -> None:
    peg_center = np.array([0.50, 0.0, 0.10], dtype=np.float32)

    # 1. Upright identity quaternion (wxyz = [1, 0, 0, 0]): local +Z aligns with world +Z
    tip_up = compute_peg_tip_pos_w(peg_center, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), peg_length_m=0.060)
    assert np.allclose(tip_up, np.array([0.50, 0.0, 0.13], dtype=np.float32), atol=1e-5)

    # 2. Downward (180 deg around X -> wxyz = [0, 1, 0, 0]): local +Z aligns with world -Z
    tip_down = compute_peg_tip_pos_w(peg_center, np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), peg_length_m=0.060)
    assert np.allclose(tip_down, np.array([0.50, 0.0, 0.07], dtype=np.float32), atol=1e-5)

    # 3. Rotated 90 deg around Y (wxyz = [cos(pi/4), 0, sin(pi/4), 0]): local +Z aligns with world +X
    q_rot90y = np.array([math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0], dtype=np.float32)
    tip_rot = compute_peg_tip_pos_w(peg_center, q_rot90y, peg_length_m=0.060)
    assert np.allclose(tip_rot, np.array([0.53, 0.0, 0.10], dtype=np.float32), atol=1e-5)

    # Verify insertion_depth_m sign: negative above hole mouth (0.035), positive inside
    geom_above = compute_peg_geometry_metrics(
        ee_pos_w=np.array([0.50, 0.0, 0.2334], dtype=np.float32),
        peg_pos_w=peg_center,
        peg_quat_wxyz=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        hole_mouth_xyz=(0.50, 0.0, 0.035),
        hole_depth_m=0.035,
        peg_length_m=0.060,
    )
    assert geom_above["insertion_depth_m"] < 0.0
