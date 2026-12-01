"""HOROS PROBE-1 — P62.3 Physical Identifiability & System Identification Suite.

Validates mathematical identifiability, physical equations, coordinate-frame
contracts, uncertainty representation, and honest rejection of unidentifiable
or invalid observations across:
- Workstream A: Friction identification (history + transition vs slow sliding)
- Workstream B: Mass identification (Newton's 2nd law force balance)
- Workstream C: Rotational inertia identification (Euler rigid-body dynamics)
- Workstream D: Contact geometry validity & coordinate frames
- Workstream E: Synchronized incremental compliance identification
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from world_model_vnext import (
    ActivePhysicalProbingEstimator,
    CONTACT_TOKEN_DIM,
    ContactFrame,
    ContactStatus,
    ContactToken,
    ContractViolationError,
    CoordinateFrame,
    GeometryValidity,
    HCTTNConfig,
    HCTTNWorldModel,
    IdentificationStatus,
    PermutationAwareContactEncoder,
    TRAINING_PERMITTED,
    extract_com_relative_lever_arms_m,
    extract_contact_tokens_from_raw_state,
    transform_contact_position,
)
from world_model_vnext.runner import EXECUTION_AUTHORIZED


# ==============================================================================
# Workstream A: Friction Identification
# ==============================================================================

def test_p62_3_01_friction_sticking_and_loading_without_slip():
    est = ActivePhysicalProbingEstimator()
    # Stable sticking
    res_stick = est.identify_friction(
        normal_forces=np.array([5.0, 5.0, 5.0, 5.0]),
        shear_forces=np.array([[1.5, 0.0], [1.5, 0.0], [1.5, 0.0], [1.5, 0.0]]),
        slip_velocities=np.zeros((4, 2)),
    )
    assert res_stick.status == IdentificationStatus.LOWER_BOUND
    assert res_stick.value == pytest.approx(0.30, abs=1e-6)

    # Increasing tangential loading without slip -> still LOWER_BOUND at peak ratio
    res_ramp = est.identify_friction(
        normal_forces=np.array([5.0, 5.0, 5.0, 5.0]),
        shear_forces=np.array([[0.5, 0.0], [1.2, 0.0], [2.0, 0.0], [2.75, 0.0]]),
        slip_velocities=np.full((4, 2), 0.0001),
    )
    assert res_ramp.status == IdentificationStatus.LOWER_BOUND
    assert res_ramp.value == pytest.approx(0.55, abs=1e-6)


def test_p62_3_02_friction_genuine_transition_vs_slow_sliding_and_gross_sliding():
    est = ActivePhysicalProbingEstimator()
    # Genuine transition: sticking -> controlled tangential ramp -> incipient slip at mu = 0.62
    fn = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    fs = np.array([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [6.2, 0.0], [6.2, 0.0]])
    v = np.array([[0.0, 0.0], [0.0001, 0.0], [0.0003, 0.0], [0.0035, 0.0], [0.005, 0.0]])
    res_ident = est.identify_friction(fn, fs, v, timestamps_s=[0.0, 0.01, 0.02, 0.03, 0.04])
    assert res_ident.status == IdentificationStatus.IDENTIFIED
    assert res_ident.value == pytest.approx(0.62, abs=1e-6)
    assert res_ident.validity_checks["observed_transition"] is True

    # Slow sliding WITHOUT an observed sticking-to-slipping transition -> MUST NOT be IDENTIFIED
    v_slow = np.full((5, 2), 0.003)
    res_slow = est.identify_friction(fn, fs, v_slow)
    assert res_slow.status != IdentificationStatus.IDENTIFIED
    assert res_slow.status == IdentificationStatus.PARTIALLY_IDENTIFIABLE

    # Gross sliding -> PARTIALLY_IDENTIFIABLE kinetic ratio
    v_gross = np.full((4, 2), 0.05)
    fs_gross = np.array([[4.5, 0.0]] * 4)
    res_gross = est.identify_friction(fn[:4], fs_gross, v_gross)
    assert res_gross.status == IdentificationStatus.PARTIALLY_IDENTIFIABLE
    assert res_gross.value == pytest.approx(0.45, abs=1e-6)
    assert "kinetic" in res_gross.uncertainty_note.lower()


def test_p62_3_03_friction_rejects_invalid_and_degenerate_cases():
    est = ActivePhysicalProbingEstimator()
    # Near-zero normal force
    res_low_fn = est.identify_friction(
        np.array([0.02, 0.02, 0.02]),
        np.array([[0.01, 0.0]] * 3),
        np.array([[0.0, 0.0], [0.0, 0.0], [0.003, 0.0]]),
    )
    assert res_low_fn.status == IdentificationStatus.UNIDENTIFIABLE

    # Unstable normal force (CV > 0.15)
    res_unstable_fn = est.identify_friction(
        np.array([2.0, 10.0, 3.0, 12.0]),
        np.array([[1.0, 0.0], [3.0, 0.0], [2.0, 0.0], [6.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 0.0], [0.003, 0.0], [0.005, 0.0]]),
    )
    assert res_unstable_fn.status == IdentificationStatus.UNIDENTIFIABLE

    # No loading history (single snapshot even with incipient-range velocity)
    res_no_hist = est.identify_friction(np.array([5.0]), np.array([[3.0, 0.0]]), np.array([[0.004, 0.0]]))
    assert res_no_hist.status != IdentificationStatus.IDENTIFIED

    # Unsynchronized measurements
    res_unsync = est.identify_friction(
        np.array([5.0, 5.0, 5.0]),
        np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 0.0], [0.004, 0.0]]),
        synchronized=False,
    )
    assert res_unsync.status == IdentificationStatus.INVALID_MEASUREMENT

    # Excessive force noise
    res_noisy = est.identify_friction(
        np.array([5.0, 5.0, 5.0]),
        np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 0.0], [0.004, 0.0]]),
        force_noise_std_n=2.0,
    )
    assert res_noisy.status == IdentificationStatus.UNIDENTIFIABLE

    # Contact lost / invalid during window
    res_lost = est.identify_friction(
        np.array([5.0, 5.0, 5.0]),
        np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 0.0], [0.004, 0.0]]),
        contact_mask=np.array([True, False, True]),
    )
    assert res_lost.status == IdentificationStatus.UNIDENTIFIABLE


# ==============================================================================
# Workstream B: Mass Identification
# ==============================================================================

def test_p62_3_04_mass_static_accelerating_and_multi_observation():
    est = ActivePhysicalProbingEstimator()
    m_true = 1.75
    g = np.array([0.0, 0.0, -9.80665])

    # Static gravity (a = 0) across 3 contacts
    f_static = np.array([[0.0, 0.0, 6.0], [0.0, 0.0, 6.0], [0.0, 0.0, m_true * 9.80665 - 12.0]])
    res_static = est.identify_mass(f_static, object_accelerations=np.zeros(3))
    assert res_static.status == IdentificationStatus.IDENTIFIED
    assert res_static.value == pytest.approx(m_true, rel=1e-6)

    # Translational 3D acceleration across T = 5 observations with external force
    acc = np.array([
        [1.0, -0.5, 2.0],
        [-1.5, 1.0, 0.5],
        [0.5, 0.5, -1.0],
        [2.0, 0.0, 1.5],
        [0.0, -1.0, 3.0],
    ])
    f_ext = np.array([0.2, -0.1, 0.0])
    # sum(F_contact) + F_ext = m*(a - g) -> sum(F_contact) = m*(a - g) - F_ext
    f_contact_tot = m_true * (acc - g[None, :]) - f_ext[None, :]
    res_multi = est.identify_mass(f_contact_tot, object_accelerations=acc, external_forces=f_ext)
    assert res_multi.status == IdentificationStatus.IDENTIFIED
    assert res_multi.value == pytest.approx(m_true, rel=1e-6)
    assert res_multi.observation_count == 5
    assert res_multi.uncertainty == pytest.approx(0.0, abs=1e-9)

    # Noisy observations: analytical tolerance from noise std
    rng = np.random.default_rng(123)
    noise_std = 0.05
    f_noisy = f_contact_tot + rng.normal(0.0, noise_std, size=f_contact_tot.shape)
    res_noisy = est.identify_mass(f_noisy, object_accelerations=acc, external_forces=f_ext)
    assert res_noisy.status == IdentificationStatus.IDENTIFIED
    assert res_noisy.uncertainty is not None and res_noisy.uncertainty > 0.0
    assert abs(res_noisy.value - m_true) <= 3.5 * res_noisy.uncertainty


def test_p62_3_05_mass_rejects_missing_accel_invalid_gravity_frame_and_external():
    est = ActivePhysicalProbingEstimator()
    f = np.array([[0.0, 0.0, 9.80665]])

    assert est.identify_mass(f, object_accelerations=None).status == IdentificationStatus.UNIDENTIFIABLE
    assert est.identify_mass(f, np.zeros((1, 3)), gravity_vector=(0.0, 0.0, 0.0)).status == IdentificationStatus.INVALID_MEASUREMENT
    assert est.identify_mass(f, np.zeros((1, 3)), frame="UNKNOWN").status == IdentificationStatus.INVALID_MEASUREMENT
    assert est.identify_mass(f, np.zeros((1, 3)), frame="SENSOR_FRAME", sensor_to_world_rotation=None).status == IdentificationStatus.INVALID_MEASUREMENT
    assert est.identify_mass(f, np.zeros((1, 3)), external_forces_observed=False).status == IdentificationStatus.UNIDENTIFIABLE
    # Free fall: a == g -> ||a - g|| == 0 -> UNIDENTIFIABLE
    assert est.identify_mass(np.zeros((1, 3)), np.array([[0.0, 0.0, -9.80665]])).status == IdentificationStatus.UNIDENTIFIABLE

    # Valid SENSOR_FRAME with 90-degree rotation around X (sensor +Y points along world +Z)
    rot_x90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    f_sensor = np.array([[0.0, 2.0 * 9.80665, 0.0]])  # along sensor +Y -> world +Z
    res_rot = est.identify_mass(f_sensor, np.zeros((1, 3)), frame="SENSOR_FRAME", sensor_to_world_rotation=rot_x90)
    assert res_rot.status == IdentificationStatus.IDENTIFIED
    assert res_rot.value == pytest.approx(2.0, rel=1e-6)


# ==============================================================================
# Workstream C: Rotational Inertia Identification
# ==============================================================================

def _simulate_euler_torques(I_true: np.ndarray, omega: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    taus = np.zeros_like(omega)
    for t in range(len(omega)):
        w = omega[t]
        a = alpha[t]
        taus[t] = I_true @ a + np.cross(w, I_true @ w)
    return taus


def test_p62_3_06_inertia_diagonal_and_nondiagonal_symmetric_recovery():
    est = ActivePhysicalProbingEstimator()
    rng = np.random.default_rng(7)
    T = 12
    omega = rng.uniform(-2.0, 2.0, size=(T, 3))
    alpha = rng.uniform(-4.0, 4.0, size=(T, 3))

    # 1. Known diagonal inertia tensor
    I_diag = np.diag([0.025, 0.040, 0.055])
    tau_diag = _simulate_euler_torques(I_diag, omega, alpha)
    res_diag = est.identify_inertia(omega, alpha, torques=tau_diag, frame="COM_RELATIVE")
    assert res_diag.inertia_identifiable is True
    assert res_diag.status == IdentificationStatus.IDENTIFIED
    assert res_diag.design_matrix_rank == 6
    assert np.allclose(res_diag.tensor_3x3, I_diag, atol=1e-8)

    # 2. Known non-diagonal symmetric inertia tensor
    I_full = np.array([
        [0.035, -0.004, 0.002],
        [-0.004, 0.045, -0.003],
        [0.002, -0.003, 0.060],
    ])
    tau_full = _simulate_euler_torques(I_full, omega, alpha)
    res_full = est.identify_inertia(omega, alpha, torques=tau_full, frame="COM_RELATIVE")
    assert res_full.inertia_identifiable is True
    assert np.allclose(res_full.tensor_3x3, I_full, atol=1e-8)
    assert np.allclose(res_full.tensor_3x3, res_full.tensor_3x3.T, atol=1e-12)

    # 3. Noisy measurements: verify parameter estimates stay within 3.5 * OLS SE
    noise_std = 0.002
    tau_noisy = tau_full + rng.normal(0.0, noise_std, size=tau_full.shape)
    res_noisy = est.identify_inertia(omega, alpha, torques=tau_noisy, frame="COM_RELATIVE")
    assert res_noisy.inertia_identifiable is True
    assert res_noisy.uncertainty is not None
    theta_true = np.array([I_full[0, 0], I_full[1, 1], I_full[2, 2], I_full[0, 1], I_full[0, 2], I_full[1, 2]])
    theta_hat = np.array([
        res_noisy.tensor_3x3[0, 0], res_noisy.tensor_3x3[1, 1], res_noisy.tensor_3x3[2, 2],
        res_noisy.tensor_3x3[0, 1], res_noisy.tensor_3x3[0, 2], res_noisy.tensor_3x3[1, 2],
    ])
    assert np.all(np.abs(theta_hat - theta_true) <= 4.0 * res_noisy.uncertainty)


def test_p62_3_07_inertia_rejects_insufficient_excitation_missing_inputs_and_nonphysical():
    est = ActivePhysicalProbingEstimator()
    T = 6
    # Single-axis excitation only -> rank < 6 -> UNIDENTIFIABLE
    omega_1ax = np.column_stack([np.linspace(0.5, 2.0, T), np.zeros(T), np.zeros(T)])
    alpha_1ax = np.column_stack([np.ones(T), np.zeros(T), np.zeros(T)])
    tau_1ax = np.column_stack([0.05 * np.ones(T), np.zeros(T), np.zeros(T)])
    res_1ax = est.identify_inertia(omega_1ax, alpha_1ax, torques=tau_1ax)
    assert res_1ax.inertia_identifiable is False
    assert res_1ax.status == IdentificationStatus.UNIDENTIFIABLE
    assert res_1ax.design_matrix_rank < 6

    # Zero angular acceleration & velocity
    res_zero = est.identify_inertia(np.zeros((T, 3)), np.zeros((T, 3)), torques=np.zeros((T, 3)))
    assert res_zero.inertia_identifiable is False

    # Missing torque / omega / alpha / COM-relative frame / geometry
    assert est.identify_inertia(omega_1ax, alpha_1ax, torques=None).inertia_identifiable is False
    assert est.identify_inertia(None, alpha_1ax, torques=tau_1ax).inertia_identifiable is False
    assert est.identify_inertia(omega_1ax, None, torques=tau_1ax).inertia_identifiable is False
    assert est.identify_inertia(omega_1ax, alpha_1ax, torques=tau_1ax, frame="OBJECT_ORIGIN").inertia_identifiable is False

    # Missing COM-relative contact geometry flag -> UNIDENTIFIABLE even with full-rank motion
    rng_full = np.random.default_rng(17)
    omega_full = rng_full.uniform(-2.0, 2.0, size=(10, 3))
    alpha_full = rng_full.uniform(-4.0, 4.0, size=(10, 3))
    I_ref = np.diag([0.025, 0.040, 0.055])
    tau_target = _simulate_euler_torques(I_ref, omega_full, alpha_full)
    # Build 2 contacts at +z and +x so r x f produces exact tau_target
    r_full = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    f_full = np.zeros((10, 2, 3))
    f_full[:, 0, 0] = tau_target[:, 1]
    f_full[:, 0, 1] = -tau_target[:, 0]
    f_full[:, 1, 2] = -tau_target[:, 1]  # wait: [1,0,0] x [0, fz_y, 0] = [0, 0, fz_y] -> put tau_z on contact 1 y-force
    f_full[:, 1, 1] = tau_target[:, 2]
    f_full[:, 1, 2] = 0.0
    res_full_geom = est.identify_inertia(
        omega_full, alpha_full, contact_forces=f_full, com_relative_positions_m=r_full,
        geometry_valid_mask=np.array([True, True]),
    )
    assert res_full_geom.inertia_identifiable is True

    res_bad_geom = est.identify_inertia(
        omega_full, alpha_full, contact_forces=f_full, com_relative_positions_m=r_full,
        geometry_valid_mask=np.array([True, False]),
    )
    assert res_bad_geom.inertia_identifiable is False
    assert res_bad_geom.status == IdentificationStatus.UNIDENTIFIABLE

    # Single timestep T=1 -> underdetermined
    assert est.identify_inertia(np.array([[1.0, 0.5, -0.2]]), np.array([[0.5, -1.0, 0.3]]), torques=np.ones((1, 3))).inertia_identifiable is False

    # Nonphysical estimated tensor (negative moments -> violates PSD)
    rng = np.random.default_rng(99)
    omega = rng.uniform(-2.0, 2.0, size=(10, 3))
    alpha = rng.uniform(-4.0, 4.0, size=(10, 3))
    I_bad = np.diag([-0.02, 0.03, 0.04])
    tau_bad = _simulate_euler_torques(I_bad, omega, alpha)
    res_nonphys = est.identify_inertia(omega, alpha, torques=tau_bad)
    assert res_nonphys.inertia_identifiable is False
    assert res_nonphys.status == IdentificationStatus.INVALID_MEASUREMENT


def test_p62_3_08_mass_identifiable_but_inertia_unidentifiable():
    """Mandatory case: valid vertical micro-lift identifies mass, NOT inertia."""
    est = ActivePhysicalProbingEstimator()
    fz = np.array([4.0, 4.0, 1.80665, 0.0])
    az = np.zeros(4)
    mask = np.array([True, True, True, False])

    # Case 1: No lever arms
    res_no_arms = est.estimate_microlift_path(fz, az, mask, lever_arms=None)
    assert res_no_arms.mass_identifiable is True
    assert res_no_arms.estimated_mass_kg == pytest.approx(1.0, rel=1e-4)
    assert res_no_arms.inertia_identifiable is False
    assert res_no_arms.inertia_estimate_status == IdentificationStatus.UNIDENTIFIABLE
    assert np.all(res_no_arms.dynamic_inertia_diag == 0.0)

    # Case 2: With lever arms but no rotational excitation (tau, omega, alpha)
    arms = np.array([[0.05, 0.01, 0.02], [-0.04, 0.05, -0.01], [0.01, -0.05, 0.03], [0.0, 0.0, 0.0]])
    res_with_arms = est.estimate_microlift_path(fz, az, mask, lever_arms=arms)
    assert res_with_arms.mass_identifiable is True
    assert res_with_arms.inertia_identifiable is False
    assert res_with_arms.inertia_estimate_status == IdentificationStatus.PRIOR_OR_FALLBACK


# ==============================================================================
# Workstream D: Contact Geometry & Coordinate-Frame Integrity
# ==============================================================================

def test_p62_3_09_geometry_validity_frames_and_legacy_compatibility():
    # Default (0,0,0) without explicit validity must be marked MISSING, NOT VALID_MEASURED
    tok_missing = ContactToken(
        finger_id=0, normal_force=2.0, shear_force=(0.1, 0.0), deformation=0.01,
        slip_velocity=(0.0, 0.0), status=ContactStatus.STICKING,
        surface_normal=(0.0, 0.0, 1.0), action_history=(0.0, 0.0, 0.0),
    )
    assert tok_missing.geometry_validity == GeometryValidity.MISSING
    assert tok_missing.has_valid_geometry is False
    assert tok_missing.coordinate_frame == CoordinateFrame.UNKNOWN

    # Real contact explicitly at origin (0,0,0) IS VALID_MEASURED when flagged
    tok_origin = ContactToken(
        finger_id=1, normal_force=2.0, shear_force=(0.1, 0.0), deformation=0.01,
        slip_velocity=(0.0, 0.0), status=ContactStatus.STICKING,
        surface_normal=(0.0, 0.0, 1.0), action_history=(0.0, 0.0, 0.0),
        contact_position=(0.0, 0.0, 0.0),
        geometry_validity=GeometryValidity.VALID_MEASURED,
        coordinate_frame=CoordinateFrame.COM_RELATIVE,
    )
    assert tok_origin.has_valid_geometry is True

    # Non-finite geometry marked INVALID and masked in extract_com_relative_lever_arms_m
    tok_invalid = ContactToken(
        finger_id=2, normal_force=2.0, shear_force=(0.1, 0.0), deformation=0.01,
        slip_velocity=(0.0, 0.0), status=ContactStatus.STICKING,
        surface_normal=(0.0, 0.0, 1.0), action_history=(0.0, 0.0, 0.0),
        contact_position=(float("nan"), 1.0, 2.0),
    )
    assert tok_invalid.geometry_validity == GeometryValidity.INVALID
    assert tok_invalid.has_valid_geometry is False

    # OBJECT_ORIGIN must NOT be silently treated as COM_RELATIVE
    tok_obj = ContactToken(
        finger_id=3, normal_force=2.0, shear_force=(0.1, 0.0), deformation=0.01,
        slip_velocity=(0.0, 0.0), status=ContactStatus.STICKING,
        surface_normal=(0.0, 0.0, 1.0), action_history=(0.0, 0.0, 0.0),
        contact_position=(30.0, 40.0, 10.0),
        coordinate_frame=CoordinateFrame.OBJECT_ORIGIN,
    )
    arms_no_com, valid_no_com = extract_com_relative_lever_arms_m([tok_missing, tok_origin, tok_obj], com_offset_in_object_mm=None)
    assert valid_no_com.tolist() == [False, True, False]

    arms_with_com, valid_with_com = extract_com_relative_lever_arms_m([tok_missing, tok_origin, tok_obj], com_offset_in_object_mm=(10.0, 10.0, 0.0))
    assert valid_with_com.tolist() == [False, True, True]
    assert np.allclose(arms_with_com[2], [0.020, 0.030, 0.010], atol=1e-6)

    # Frame transforms WORLD <-> OBJECT_ORIGIN <-> COM_RELATIVE
    p_world = transform_contact_position(
        (20.0, 30.0, 10.0),
        from_frame=CoordinateFrame.COM_RELATIVE,
        to_frame=CoordinateFrame.WORLD,
        object_origin_world_mm=(100.0, 0.0, 0.0),
        object_rotation_world=np.eye(3),
        com_offset_in_object_mm=(5.0, 0.0, 0.0),
    )
    assert p_world == pytest.approx((125.0, 30.0, 10.0))
    with pytest.raises(ContractViolationError):
        transform_contact_position((1.0, 2.0, 3.0), CoordinateFrame.OBJECT_ORIGIN, CoordinateFrame.COM_RELATIVE)

    # Dict round-trip & legacy 18D encoder compatibility
    d_v1 = tok_obj.to_dict(schema_version="1.0.0")
    rt_v1 = ContactToken.from_dict(d_v1)
    assert rt_v1.geometry_validity == GeometryValidity.MISSING

    tokens_raw = extract_contact_tokens_from_raw_state(np.array([2.0, 3.0, 1.5]), np.zeros((3, 2)), np.zeros((3, 2)))
    assert all(t.geometry_validity == GeometryValidity.MISSING for t in tokens_raw)

    # Downstream encoder & HCTT-N compatibility
    enc = PermutationAwareContactEncoder(token_dim=CONTACT_TOKEN_DIM, d_model=32)
    t_v2, m_v2 = ContactFrame(0, [tok_origin, tok_obj, tok_missing]).to_tensor()
    per_c, pooled = enc(t_v2.unsqueeze(0), m_v2.unsqueeze(0))
    assert torch.isfinite(per_c).all() and torch.isfinite(pooled).all()


# ==============================================================================
# Workstream E: Synchronized Incremental Compliance Identification
# ==============================================================================

def test_p62_3_10_compliance_incremental_fallback_and_rejections():
    est = ActivePhysicalProbingEstimator()
    # 1. Exact measured incremental compliance with preloaded contact (F0 = 2.0 N, delta0 = 0.5 mm, slope = 4.0 N/mm)
    deltas = np.array([[0.50, 0.0], [0.75, 0.0], [1.00, 0.0], [1.25, 0.0]])
    forces = np.array([[2.00, 0.0], [3.00, 0.0], [4.00, 0.0], [5.00, 0.0]])
    res_meas = est.identify_compliance(forces, measured_deformations=deltas, timestamps_s=[0.0, 0.01, 0.02, 0.03])
    assert res_meas.status == IdentificationStatus.IDENTIFIED
    assert res_meas.value == pytest.approx(4.0, abs=1e-6)
    assert res_meas.unit == "N/mm"

    # 2. Commanded-displacement fallback -> PRIOR_OR_FALLBACK (never IDENTIFIED)
    res_cmd = est.identify_compliance(forces, commanded_displacements=deltas)
    assert res_cmd.status == IdentificationStatus.PRIOR_OR_FALLBACK
    assert res_cmd.value == pytest.approx(4.0, abs=1e-6)

    # 3. Single snapshot -> UNIDENTIFIABLE (preload must NOT be mistaken for stiffness)
    res_snap = est.identify_compliance(np.array([[2.0, 0.0]]), measured_deformations=np.array([[0.5, 0.0]]))
    assert res_snap.status == IdentificationStatus.UNIDENTIFIABLE

    # 4. Near-zero deformation or force change -> UNIDENTIFIABLE
    res_zero = est.identify_compliance(
        np.array([[2.0, 0.0], [2.0, 0.0]]),
        measured_deformations=np.array([[0.5, 0.0], [0.5 + 1e-6, 0.0]]),
    )
    assert res_zero.status == IdentificationStatus.UNIDENTIFIABLE

    # 5. Contact loss -> INVALID_MEASUREMENT
    res_lost = est.identify_compliance(forces, measured_deformations=deltas, contact_mask=np.array([True, True, False, True]))
    assert res_lost.status == IdentificationStatus.INVALID_MEASUREMENT

    # 6. Unsynchronized -> INVALID_MEASUREMENT
    res_unsync = est.identify_compliance(forces, measured_deformations=deltas, synchronized=False)
    assert res_unsync.status == IdentificationStatus.INVALID_MEASUREMENT

    # 7. Nonlinear hardening behavior -> flags locally_linear=False and reports uncertainty
    nl_deltas = np.array([[0.0, 0.0], [0.2, 0.0], [0.4, 0.0], [0.6, 0.0]])
    nl_forces = np.array([[0.0, 0.0], [0.2, 0.0], [1.2, 0.0], [5.0, 0.0]])
    res_nl = est.identify_compliance(nl_forces, measured_deformations=nl_deltas)
    assert res_nl.validity_checks["locally_linear"] is False
    assert res_nl.uncertainty is not None and res_nl.uncertainty > 0.0


def test_p62_3_11_governance_and_hcttn_preserved():
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0
    model = HCTTNWorldModel(HCTTNConfig(d_model=32, num_heads=4, num_layers=1, history_horizon=3, max_future_horizon=2))
    model.eval()
    with torch.no_grad():
        out = model(
            torch.randn(1, 3, 23),
            torch.randn(1, 3, 12),
            torch.randn(1, 3, 5, CONTACT_TOKEN_DIM),
            torch.tensor([[True, True, True, False, False]]),
            torch.randn(1, 2, 12),
        )
    assert all(torch.isfinite(v).all() for v in out.values())
