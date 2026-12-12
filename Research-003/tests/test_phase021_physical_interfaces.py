"""Phase 0.2.1 physical interface, URDF/mesh, HDF5 storage, and firewall tests."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_3D = REPO_ROOT / "Research-003" / "src"
if str(SRC_3D) not in sys.path:
    sys.path.insert(0, str(SRC_3D))

from probe1_3d.data_storage import (  # noqa: E402
    MultimodalEpisodePayload,
    load_observables_only_hdf5,
    load_privileged_targets_hdf5,
    save_episode_hdf5,
)
from probe1_3d.dataset_schema import (  # noqa: E402
    EpisodeManifestRecord,
    SplitFirewall,
    validate_manifest_records,
)
from probe1_3d.hctt_adapter import HCTT15DNonPrivilegedAdapter, rotation_matrix_to_rpy_rad  # noqa: E402
from probe1_3d.isaac_peginhole_env import (  # noqa: E402
    IsaacLabPegInHoleEnvConfig,
    build_isaac_lab_scene_descriptor,
    check_isaac_lab_runtime,
    instantiate_isaac_lab_scene,
)
from probe1_3d.sim_assets import (  # noqa: E402
    FRANKA_LICENSE,
    FRANKA_PINNED_COMMIT,
    PegFixtureGeometrySpec,
    build_franka_panda_peg_urdf,
    compute_panda_fk,
    generate_cylinder_obj,
    generate_hole_fixture_obj,
    validate_obj_mesh_watertight,
    validate_urdf_structure,
)


def test_hctt_peg_tip_velocity_omega_cross_r_and_wrench_moment_arm():
    adapter = HCTT15DNonPrivilegedAdapter(nominal_hole_pose_se3=np.eye(4))
    ee = np.eye(4, dtype=np.float64)
    # Pure angular velocity omega_y = 2.0 rad/s around Y; r_ee_to_peg = [0, 0, 0.06] m
    # omega x r = [0, 2, 0] x [0, 0, 0.06] = [0.12, 0, 0] m/s = [120, 0, 0] mm/s
    obs = {
        "ee_pose_se3": ee,
        "ee_twist": np.array([0.0, 0.0, 0.0, 0.0, 2.0, 0.0]),
        "wrench_6d": np.array([10.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
    }
    s15 = adapter.convert_step(obs)
    assert np.allclose(s15[3:6], [120.0, 0.0, 0.0], atol=1e-4)
    # tau_peg = tau_ee - r x F = [0, 1, 0] - ([0, 0, 0.06] x [10, 0, 0]) = [0, 1 - 0.6, 0] = [0, 0.4, 0]
    assert np.allclose(s15[9:15], [10.0, 0.0, 0.0, 0.0, 0.4, 0.0], atol=1e-5)


def test_hctt_singular_rotation_and_action_conversion():
    # +90 deg pitch singularity
    rot_sing = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    rpy_deg = np.rad2deg(rotation_matrix_to_rpy_rad(rot_sing))
    assert np.all(np.isfinite(rpy_deg))
    assert math.isclose(rpy_deg[1], 90.0, abs_tol=1e-4)

    adapter = HCTT15DNonPrivilegedAdapter()
    act_mm_deg = adapter.convert_action_100hz_m_rad_to_hctt_mm_deg(
        np.array([0.001, -0.002, 0.003, math.radians(1.5), 0.0, 0.0])
    )
    assert np.allclose(act_mm_deg, [1.0, -2.0, 3.0, 1.5, 0.0, 0.0], atol=1e-4)


def test_franka_panda_urdf_fk_and_watertight_meshes():
    urdf = build_franka_panda_peg_urdf()
    meta = validate_urdf_structure(urdf)
    assert meta["license"] == FRANKA_LICENSE
    assert meta["upstream_commit"] == FRANKA_PINNED_COMMIT

    fk = compute_panda_fk(np.zeros(7, dtype=np.float64), peg_length_m=0.060)
    assert fk["panda_link8"].shape == (4, 4)
    assert fk["peg_tip"].shape == (4, 4)
    # At q=0, peg_tip is 0.060 m ahead of panda_link8 along its Z axis
    diff = np.linalg.norm(fk["peg_tip"][:3, 3] - fk["panda_link8"][:3, 3])
    assert math.isclose(diff, 0.060, abs_tol=1e-6)

    spec = PegFixtureGeometrySpec(clearance_mm=0.45)
    peg_obj, _ = generate_cylinder_obj(spec.peg_radius_m, spec.peg_length_m, spec.radial_segments)
    hole_obj, _ = generate_hole_fixture_obj(spec.hole_radius_m, spec.hole_radius_m + 0.015, spec.hole_depth_m, spec.radial_segments)
    peg_val = validate_obj_mesh_watertight(peg_obj)
    hole_val = validate_obj_mesh_watertight(hole_obj)
    assert peg_val["watertight"] is True and peg_val["euler_characteristic"] == 2
    assert hole_val["watertight"] is True and hole_val["euler_characteristic"] == 0
    assert spec.hole_radius_m - spec.peg_radius_m > 0.0


def test_isaac_lab_scene_descriptor_and_fail_closed_runtime():
    cfg = IsaacLabPegInHoleEnvConfig()
    desc = build_isaac_lab_scene_descriptor(cfg)
    assert desc["isaac_lab_version"] == "2.3"
    assert desc["isaac_sim_version"] == "5.1"
    assert desc["robot_articulation"]["upstream_commit"] == FRANKA_PINNED_COMMIT
    rt = check_isaac_lab_runtime()
    if not rt["isaac_lab_available"]:
        with pytest.raises(RuntimeError, match="not installed"):
            instantiate_isaac_lab_scene(cfg)


def test_hdf5_multimodal_round_trip_and_firewall(tmp_path: Path):
    obs = {
        "timestamps_s": np.array([0.0, 0.05], dtype=np.float64),
        "wrist_rgb": np.zeros((2, 180, 320, 3), dtype=np.uint8),
        "wrist_depth": np.ones((2, 180, 320), dtype=np.float32),
        "workspace_rgb": np.zeros((2, 180, 320, 3), dtype=np.uint8),
        "workspace_depth": np.ones((2, 180, 320), dtype=np.float32),
        "q": np.zeros((2, 7), dtype=np.float32),
        "dq": np.zeros((2, 7), dtype=np.float32),
        "ee_pose_se3": np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 2, axis=0),
        "ee_twist": np.zeros((2, 6), dtype=np.float32),
        "wrench_6d": np.zeros((2, 6), dtype=np.float32),
        "taxel_forces_3d": np.zeros((2, 64, 3), dtype=np.float32),
        "control_subactions": np.zeros((2, 5, 6), dtype=np.float32),
    }
    priv = {
        "peg_pose_se3": np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 2, axis=0),
        "hole_pose_se3": np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 2, axis=0),
        "contact_points_w": np.zeros((2, 1, 3), dtype=np.float32),
        "contact_normals_w": np.zeros((2, 1, 3), dtype=np.float32),
        "contact_mode": np.array([0, 0], dtype=np.int64),
        "friction_mu": np.array([0.45], dtype=np.float32),
        "mass_kg": np.array([0.35], dtype=np.float32),
        "clearance_mm": np.array([0.45], dtype=np.float32),
        "compliance_stiffness_n_m": np.array([5000.0], dtype=np.float32),
    }
    payload = MultimodalEpisodePayload(
        episode_id="ep_hdf5_001",
        group_id="grp_001",
        seed=3402026,
        task="peg_in_hole",
        stratum="nominal",
        asset_revision=FRANKA_PINNED_COMMIT,
        simulator_version="isaac_lab_2.3_isaac_sim_5.1",
        camera_calibration={"wrist_rgbd": {"fx": 260.0}},
        observables=obs,
        privileged_targets=priv,
    )
    h5_path = tmp_path / "ep_hdf5_001.h5"
    rec = save_episode_hdf5(h5_path, payload)
    loaded_obs = load_observables_only_hdf5(h5_path, expected_obs_sha256=rec.obs_payload_sha256)
    loaded_priv = load_privileged_targets_hdf5(h5_path, expected_priv_sha256=rec.priv_payload_sha256)
    assert set(loaded_obs["observables"].keys()) == set(obs.keys())
    assert set(loaded_priv.keys()) == set(priv.keys())

    fw = SplitFirewall(allow_calib=False, allow_test=False)
    filtered = fw.filter_inputs_for_model(loaded_obs, split_name="train", expected_obs_sha256=rec.obs_payload_sha256)
    assert "q" in filtered

    # Nested privileged key rejection
    bad_nested = {"observables": {"q": obs["q"], "nested": {"friction_mu": 0.5}}}
    with pytest.raises(ValueError, match="unknown|Privileged"):
        fw.filter_inputs_for_model(bad_nested, split_name="train")

    # Unknown key rejection by allowlist
    with pytest.raises(ValueError, match="allowlist"):
        fw.filter_inputs_for_model({"observables": {"q": obs["q"], "unexpected_key": 1}}, split_name="train")

    # Duplicate manifest detection
    with pytest.raises(ValueError, match="Duplicate"):
        validate_manifest_records([rec, rec])
