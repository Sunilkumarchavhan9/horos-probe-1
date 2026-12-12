"""Unit and schema tests for PROBE-1 Phase 0.2 simulator & dataset infrastructure."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_3D = REPO_ROOT / "Research-003" / "src"
if str(SRC_3D) not in sys.path:
    sys.path.insert(0, str(SRC_3D))

from probe1_3d.dataset_schema import (  # noqa: E402
    EpisodeManifestRecord,
    SplitFirewall,
    assign_grouped_splits,
    compute_record_integrity_sha256,
    validate_timestamp_alignment,
)
from probe1_3d.hctt_adapter import HCTT15DNonPrivilegedAdapter  # noqa: E402
from probe1_3d.isaac_peginhole_env import (  # noqa: E402
    ACTION_REPRESENTATION_ID,
    DeterministicEpisodeRecorder,
    IsaacLabPegInHoleEnvConfig,
    ObservableStepFrame,
    PrivilegedPegInHoleTargets,
    assert_no_privileged_keys,
    validate_counterfactual_pair_initialization,
)
from probe1_3d.sim_assets import (  # noqa: E402
    PegFixtureGeometrySpec,
    build_franka_panda_peg_urdf,
    generate_cylinder_obj,
    generate_hole_fixture_obj,
    validate_obj_mesh_watertight,
    validate_urdf_structure,
)


def test_urdf_and_mesh_assets_valid():
    spec = PegFixtureGeometrySpec()
    urdf = build_franka_panda_peg_urdf(peg_length_m=spec.peg_length_m, peg_diameter_m=spec.peg_diameter_m)
    info = validate_urdf_structure(urdf)
    assert info["valid"] is True
    assert info["num_revolute_joints"] == 7

    peg_obj, peg_stats = generate_cylinder_obj(spec.peg_radius_m, spec.peg_length_m, spec.radial_segments)
    hole_obj, hole_stats = generate_hole_fixture_obj(spec.hole_radius_m, spec.hole_radius_m + 0.015, spec.hole_depth_m, spec.radial_segments)
    assert peg_stats["num_vertices"] > 0 and peg_stats["num_faces"] > 0
    assert hole_stats["num_vertices"] > 0 and hole_stats["num_faces"] > 0
    assert validate_obj_mesh_watertight(peg_obj)["watertight"] is True
    assert validate_obj_mesh_watertight(hole_obj)["watertight"] is True


def test_cameras_tactile_and_episode_recorder():
    cfg = IsaacLabPegInHoleEnvConfig()
    assert cfg.isaac_lab_version == "2.3"
    assert cfg.isaac_sim_version == "5.1"
    assert cfg.wrist_camera.intrinsics_matrix().shape == (3, 3)
    assert cfg.workspace_camera.extrinsics_matrix().shape == (4, 4)

    rec = DeterministicEpisodeRecorder(episode_id="ep_001", seed=3402026, env_config=cfg)
    for k in range(3):
        obs = ObservableStepFrame(
            timestamp_s=k * 0.05,
            q=np.zeros(7, dtype=np.float64),
            dq=np.zeros(7, dtype=np.float64),
            ee_pose_se3=np.eye(4, dtype=np.float64),
            ee_twist=np.zeros(6, dtype=np.float64),
            wrench_6d=np.zeros(6, dtype=np.float64),
            taxel_forces_3d=np.zeros((64, 3), dtype=np.float64),
            wrist_rgb_shape=(180, 320, 3),
            wrist_depth_shape=(180, 320),
            workspace_rgb_shape=(180, 320, 3),
            workspace_depth_shape=(180, 320),
            control_subactions=np.zeros((5, 6), dtype=np.float64),
        )
        priv = PrivilegedPegInHoleTargets(
            peg_pose_se3=np.eye(4, dtype=np.float64),
            hole_pose_se3=np.eye(4, dtype=np.float64),
            contact_points_w=np.zeros((1, 3), dtype=np.float64),
            contact_normals_w=np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
            contact_mode=0,
            friction_mu=0.45,
            mass_kg=0.35,
            clearance_mm=0.45,
            compliance_stiffness_n_m=5000.0,
        )
        rec.record_step(obs, priv)
    assert len(rec.initial_observation_digest()) == 64

    bad_obs = ObservableStepFrame(
        timestamp_s=0.12,  # misaligned (expected 0.15)
        q=np.zeros(7), dq=np.zeros(7), ee_pose_se3=np.eye(4), ee_twist=np.zeros(6),
        wrench_6d=np.zeros(6), taxel_forces_3d=np.zeros((64, 3)),
        wrist_rgb_shape=(180, 320, 3), wrist_depth_shape=(180, 320),
        workspace_rgb_shape=(180, 320, 3), workspace_depth_shape=(180, 320),
        control_subactions=np.zeros((5, 6)),
    )
    with pytest.raises(ValueError, match="misalignment"):
        rec.record_step(bad_obs, priv)


def test_counterfactual_initialization_rules():
    validate_counterfactual_pair_initialization(
        intervention_type="friction",
        base_clearance_mm=0.45,
        variant_clearance_mm=0.45,
        reused_initial_rgbd=True,
    )
    with pytest.raises(ValueError, match="MUST be rendered separately"):
        validate_counterfactual_pair_initialization(
            intervention_type="clearance",
            base_clearance_mm=0.15,
            variant_clearance_mm=0.60,
            reused_initial_rgbd=True,
        )


def test_timestamp_alignment_grouped_splits_and_firewall():
    validate_timestamp_alignment([0.0, 0.05, 0.10], [i * 0.01 for i in range(10)])
    with pytest.raises(ValueError, match="Expected 10 control steps"):
        validate_timestamp_alignment([0.0, 0.05, 0.10], [0.0, 0.01])

    records = []
    for g in range(20):
        gid = f"pair_{g:03d}"
        for v in range(2):
            rec = EpisodeManifestRecord(
                episode_id=f"ep_{g:03d}_{v}",
                group_id=gid,
                seed=3402026 + g,
                task="peg_in_hole",
                stratum="nominal",
                control_hz=100,
                observation_hz=20,
                num_obs_frames=20,
                num_control_steps=95,
                action_representation=ACTION_REPRESENTATION_ID,
                obs_payload_sha256="a" * 64,
                priv_payload_sha256="b" * 64,
                counterfactual_pair_id=gid,
                intervention_type="friction",
            )
            assert len(compute_record_integrity_sha256(rec)) == 64
            records.append(rec)

    splits = assign_grouped_splits(records, seed=3402026)
    assert sum(len(v) for v in splits.values()) == 40
    # Each pair of 2 stays together in one split
    for sp, recs in splits.items():
        assert len(recs) % 2 == 0

    fw = SplitFirewall(allow_calib=False, allow_test=False)
    fw.assert_split_access_permitted("train")
    fw.assert_split_access_permitted("val")
    with pytest.raises(PermissionError, match="calib"):
        fw.assert_split_access_permitted("calib")
    with pytest.raises(PermissionError, match="test"):
        fw.assert_split_access_permitted("test")


def test_hctt_15d_non_privileged_adapter():
    adapter = HCTT15DNonPrivilegedAdapter(nominal_hole_pose_se3=np.eye(4))
    ee = np.eye(4, dtype=np.float64)
    ee[:3, 3] = [0.002, -0.001, 0.015]  # 2mm, -1mm, 15mm
    obs = {
        "ee_pose_se3": ee,
        "ee_twist": np.array([0.01, 0.0, -0.02, 0.0, 0.0, 0.0]),
        "wrench_6d": np.array([0.5, -0.2, 3.0, 0.01, 0.0, 0.0]),
    }
    s15 = adapter.convert_step(obs)
    assert s15.shape == (15,)
    assert np.allclose(s15[:3], [2.0, -1.0, 75.0], atol=1e-4)  # 15 mm EE + 60 mm peg tip along +Z
    assert np.allclose(s15[3:6], [10.0, 0.0, -20.0], atol=1e-4)
    assert np.allclose(s15[9:15], [0.5, -0.2, 3.0, 0.01 + 0.06 * (-0.2), 0.0 - 0.06 * 0.5, 0.0], atol=1e-5)

    obs_leaked = dict(obs, peg_pose_se3=np.eye(4))
    with pytest.raises(ValueError, match="Privileged"):
        adapter.convert_step(obs_leaked)
    with pytest.raises(ValueError, match="Privileged"):
        assert_no_privileged_keys({"friction_mu": 0.4})
