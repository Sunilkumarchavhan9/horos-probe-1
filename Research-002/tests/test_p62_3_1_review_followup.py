"""HOROS PROBE-1 — P62.3.1 Post-Merge Scientific Integrity & Review Follow-up Tests.

Covers all 11 actionable findings and all 18 minor findings from PR #55:
- Friction transition continuity (no intervening gross slip), missing slip velocity,
  required timestamps, invalid force_noise_std_n, scalar rank rejection, sliding-only average.
- Compliance linearity rejection (nonlinear R^2 < 0.70 must NOT be IDENTIFIED),
  strict dual-prior requirement for incremental probing, unclipped measured ratio, array rank validation.
- Mass force-balance residual validation (single-timestep and multi-timestep),
  independence from lever-arm conditioning, missing vertical acceleration staying missing,
  inactive contact NaN masking, WORLD vs SENSOR_FRAME rotation validation, shape checks.
- Inertia geometry_valid_mask shape enforcement (reject (T, 1)), CoordinateFrame enum normalization,
  malformed torque/kinematic vector rejection.
- ContactToken explicit UNKNOWN frame preservation, legacy [0,0,0] placeholder remaining MISSING,
  translation vector validation (reject scalar/NaN), reflection rejection (det != +1),
  18D metadata rejection, unsupported schema version rejection, raw position shape guard.
"""

from __future__ import annotations

import numpy as np
import pytest

from world_model_vnext import (
    ActivePhysicalProbingEstimator,
    ContactStatus,
    ContactToken,
    ContractViolationError,
    CoordinateFrame,
    GeometryValidity,
    IdentificationStatus,
    extract_com_relative_lever_arms_m,
    extract_contact_tokens_from_raw_state,
    transform_contact_position,
)


# ==============================================================================
# Section 2A & 2B & Minor: Friction Findings
# ==============================================================================

def test_p62_3_1_01_friction_transition_continuity_and_timestamps():
    est = ActivePhysicalProbingEstimator()
    ts = [0.0, 0.01, 0.02]

    # Valid uninterrupted sticking [0, 0] -> incipient [0.004] with controlled ramp -> IDENTIFIED
    res_ok = est.identify_friction(
        normal_forces=np.array([10.0, 10.0, 10.0]),
        shear_forces=np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
        slip_velocities=np.array([[0.0, 0.0], [0.0, 0.0], [0.004, 0.0]]),
        timestamps_s=ts,
    )
    assert res_ok.status == IdentificationStatus.IDENTIFIED
    assert res_ok.value == pytest.approx(0.30, abs=1e-6)

    # Intervening gross slip [0, 0.02, 0.004] -> MUST NOT be IDENTIFIED
    res_gross_between = est.identify_friction(
        normal_forces=np.array([10.0, 10.0, 10.0]),
        shear_forces=np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
        slip_velocities=np.array([[0.0, 0.0], [0.02, 0.0], [0.004, 0.0]]),
        timestamps_s=ts,
    )
    assert res_gross_between.status != IdentificationStatus.IDENTIFIED
    assert res_gross_between.status == IdentificationStatus.PARTIALLY_IDENTIFIABLE

    # Missing timestamps_s -> MUST NOT return IDENTIFIED
    res_no_ts = est.identify_friction(
        normal_forces=np.array([10.0, 10.0, 10.0]),
        shear_forces=np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
        slip_velocities=np.array([[0.0, 0.0], [0.0, 0.0], [0.004, 0.0]]),
        timestamps_s=None,
    )
    assert res_no_ts.status == IdentificationStatus.PARTIALLY_IDENTIFIABLE

    # Sliding-only average check: ratios [0.1, 0.1, 0.5] with speeds [0, 0, 0.02] -> 0.5, not 0.2333
    res_slide_only = est.identify_friction(
        normal_forces=np.array([10.0, 10.0, 10.0]),
        shear_forces=np.array([[1.0, 0.0], [1.0, 0.0], [5.0, 0.0]]),
        slip_velocities=np.array([[0.0, 0.0], [0.0, 0.0], [0.02, 0.0]]),
        timestamps_s=ts,
    )
    assert res_slide_only.status == IdentificationStatus.PARTIALLY_IDENTIFIABLE
    assert res_slide_only.value == pytest.approx(0.50, abs=1e-6)


def test_p62_3_1_02_friction_missing_slip_invalid_noise_and_scalar_rank():
    est = ActivePhysicalProbingEstimator()

    # estimate_tangential_path with slip_velocities=None -> friction_results UNIDENTIFIABLE (not LOWER_BOUND)
    fn = np.array([5.0, 5.0])
    fs = np.array([[2.0, 0.0], [3.0, 0.0]])
    disp = np.array([[0.1, 0.0], [0.1, 0.0]])
    mask = np.array([True, True])
    res_no_slip = est.estimate_tangential_path(fn, fs, disp, mask, slip_velocities=None)
    assert all(r.status == IdentificationStatus.UNIDENTIFIABLE for r in res_no_slip.friction_results)

    # With measured sticking slip_velocities -> LOWER_BOUND
    res_measured_stick = est.estimate_tangential_path(
        fn, fs, disp, mask, slip_velocities=np.array([[0.0001, 0.0], [0.0001, 0.0]])
    )
    assert all(r.status == IdentificationStatus.LOWER_BOUND for r in res_measured_stick.friction_results)

    # Negative / NaN force_noise_std_n -> INVALID_MEASUREMENT
    for bad_std in (-1.0, float("nan"), float("inf")):
        res_bad_std = est.identify_friction(
            np.array([10.0, 10.0, 10.0]),
            np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
            np.array([[0.0, 0.0], [0.0, 0.0], [0.004, 0.0]]),
            timestamps_s=[0.0, 0.01, 0.02],
            force_noise_std_n=bad_std,
        )
        assert res_bad_std.status == IdentificationStatus.INVALID_MEASUREMENT

    # 0D scalar array -> INVALID_MEASUREMENT instead of IndexError
    res_scalar = est.identify_friction(np.array(10.0), np.array(1.0), np.array(0.0))
    assert res_scalar.status == IdentificationStatus.INVALID_MEASUREMENT


# ==============================================================================
# Section 2C & 2D & Minor: Compliance Findings
# ==============================================================================

def test_p62_3_1_03_compliance_linearity_priors_ranks_and_unclipped_ratio():
    est = ActivePhysicalProbingEstimator()

    # Nonlinear hardening fixture must NOT return IDENTIFIED
    nl_deltas = np.array([[0.0, 0.0], [0.2, 0.0], [0.4, 0.0], [0.6, 0.0]])
    nl_forces = np.array([[0.0, 0.0], [0.2, 0.0], [1.2, 0.0], [5.0, 0.0]])
    res_nl = est.identify_compliance(nl_forces, measured_deformations=nl_deltas)
    assert res_nl.status == IdentificationStatus.PARTIALLY_IDENTIFIABLE
    assert res_nl.is_identified is False
    assert res_nl.rejection_reason is not None

    # Scalar 0D arrays -> INVALID_MEASUREMENT instead of IndexError
    assert est.identify_compliance(np.array(1.0), measured_deformations=np.array([0.1, 0.2])).status == IdentificationStatus.INVALID_MEASUREMENT
    assert est.identify_compliance(np.array([1.0, 2.0]), measured_deformations=np.array(0.1)).status == IdentificationStatus.INVALID_MEASUREMENT

    # Partial prior combinations in estimate_tangential_path -> MUST return UNIDENTIFIABLE
    fn = np.array([5.0])
    fs = np.array([[2.0, 0.0]])
    disp = np.array([[0.5, 0.0]])
    m_def = np.array([0.5])
    mask = np.array([True])

    # Measured path with only prev_displacements (missing prev_shear_forces & prev_measured_deformations)
    r_partial1 = est.estimate_tangential_path(fn, fs, disp, mask, prev_displacements=np.array([[0.1, 0.0]]), measured_deformations=m_def)
    assert r_partial1.compliance_results[0].status == IdentificationStatus.UNIDENTIFIABLE

    # Measured path with prev_shear_forces but missing prev_measured_deformations
    r_partial2 = est.estimate_tangential_path(fn, fs, disp, mask, prev_shear_forces=np.array([[0.5, 0.0]]), measured_deformations=m_def)
    assert r_partial2.compliance_results[0].status == IdentificationStatus.UNIDENTIFIABLE

    # Fallback path with prev_shear_forces but missing prev_displacements
    r_partial3 = est.estimate_tangential_path(fn, fs, disp, mask, prev_shear_forces=np.array([[0.5, 0.0]]))
    assert r_partial3.compliance_results[0].status == IdentificationStatus.UNIDENTIFIABLE

    # Complete measured priors with stiff increment (2 N / 0.001 mm = 2000 N/mm) -> unclipped in compliance_results
    r_stiff = est.estimate_tangential_path(
        fn,
        np.array([[3.0, 0.0]]),
        disp,
        mask,
        prev_shear_forces=np.array([[1.0, 0.0]]),
        measured_deformations=np.array([0.101]),
        prev_measured_deformations=np.array([0.100]),
    )
    assert r_stiff.compliance_results[0].status == IdentificationStatus.IDENTIFIED
    assert r_stiff.compliance_results[0].value == pytest.approx(2000.0, rel=1e-4)


# ==============================================================================
# Section 2E, 2F, 2G & Minor: Mass Findings
# ==============================================================================

def test_p62_3_1_04_mass_residuals_nan_masking_shapes_and_world_rotation():
    est = ActivePhysicalProbingEstimator()

    # Large unexplained horizontal force [100, 0, 9.80665] at rest -> MUST reject
    res_unbal = est.identify_mass(np.array([[100.0, 0.0, 9.80665]]), object_accelerations=np.zeros((1, 3)))
    assert res_unbal.status == IdentificationStatus.INVALID_MEASUREMENT
    assert res_unbal.validity_checks["force_balance_consistent"] is False

    # Balanced vertical force still passes
    res_bal = est.identify_mass(np.array([[0.0, 0.0, 9.80665]]), object_accelerations=np.zeros((1, 3)))
    assert res_bal.status == IdentificationStatus.IDENTIFIED
    assert res_bal.value == pytest.approx(1.0, rel=1e-6)

    # Inactive contact with NaN force must be excluded before summing (batched 3D)
    f_batch = np.array([
        [[0.0, 0.0, 4.903325], [0.0, 0.0, 4.903325], [np.nan, np.nan, np.nan]],
        [[0.0, 0.0, 4.903325], [0.0, 0.0, 4.903325], [np.nan, np.nan, np.nan]],
    ])
    res_nan_masked = est.identify_mass(
        f_batch,
        object_accelerations=np.zeros((2, 3)),
        contact_mask=np.array([True, True, False]),
    )
    assert res_nan_masked.status == IdentificationStatus.IDENTIFIED
    assert res_nan_masked.value == pytest.approx(1.0, rel=1e-6)

    # Malformed acceleration & external force shapes -> INVALID_MEASUREMENT
    assert est.identify_mass(np.zeros((3, 3)), object_accelerations=np.array([1.0, 2.0])).status == IdentificationStatus.INVALID_MEASUREMENT
    assert est.identify_mass(np.zeros((2, 3)), object_accelerations=np.zeros((2, 3)), external_forces=np.array([1.0, 2.0])).status == IdentificationStatus.INVALID_MEASUREMENT

    # Contradictory non-identity rotation with frame="WORLD" -> INVALID_MEASUREMENT
    rot_x90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    res_world_rot = est.identify_mass(
        np.array([[0.0, 0.0, 9.80665]]),
        object_accelerations=np.zeros((1, 3)),
        frame="WORLD",
        sensor_to_world_rotation=rot_x90,
    )
    assert res_world_rot.status == IdentificationStatus.INVALID_MEASUREMENT


def test_p62_3_1_05_mass_inertia_independence_and_missing_vertical_accel():
    est = ActivePhysicalProbingEstimator()
    fz = np.array([4.0, 4.0, 1.80665])
    az_zero = np.zeros(3)
    mask = np.array([True, True, True])

    # Coplanar / ill-conditioned lever arms: mass MUST still be identified while inertia is unidentifiable
    coplanar_arms = np.array([[0.05, 0.0, 0.0], [-0.05, 0.05, 0.0], [0.0, -0.05, 0.0]])
    res_coplanar = est.estimate_microlift_path(fz, az_zero, mask, lever_arms=coplanar_arms)
    assert res_coplanar.mass_identifiable is True
    assert res_coplanar.estimated_mass_kg == pytest.approx(1.0, rel=1e-4)
    assert res_coplanar.inertia_identifiable is False

    # Empty / None vertical_accelerations -> MUST NOT synthesize zero acceleration
    for empty_az in (np.array([]), None):
        res_empty_az = est.estimate_microlift_path(fz, empty_az, mask)
        assert res_empty_az.mass_identifiable is False
        assert res_empty_az.lift_identifiable is False
        assert res_empty_az.mass_result is not None
        assert res_empty_az.mass_result.status == IdentificationStatus.UNIDENTIFIABLE


# ==============================================================================
# Section 3 & Minor: Inertia Findings
# ==============================================================================

def test_p62_3_1_06_inertia_mask_shapes_enum_frame_and_malformed_vectors():
    est = ActivePhysicalProbingEstimator()
    rng = np.random.default_rng(19)
    T = 8
    omega = rng.uniform(-2.0, 2.0, size=(T, 3))
    alpha = rng.uniform(-4.0, 4.0, size=(T, 3))
    I_ref = np.diag([0.025, 0.040, 0.055])
    tau = np.array([I_ref @ alpha[t] + np.cross(omega[t], I_ref @ omega[t]) for t in range(T)])

    # CoordinateFrame.COM_RELATIVE enum member accepted
    res_enum = est.identify_inertia(omega, alpha, torques=tau, frame=CoordinateFrame.COM_RELATIVE)
    assert res_enum.inertia_identifiable is True

    # Malformed 2-component torque or kinematic vectors -> INVALID_MEASUREMENT (no ValueError)
    assert est.identify_inertia(omega, alpha, torques=np.array([1.0, 2.0])).status == IdentificationStatus.INVALID_MEASUREMENT
    assert est.identify_inertia(np.array([1.0, 2.0]), alpha, torques=tau).status == IdentificationStatus.INVALID_MEASUREMENT

    # Reject (T, 1) geometry_valid_mask when forces are (T, 2, 3)
    f_c = np.ones((T, 2, 3))
    r_c = np.array([[0.0, 0.0, 0.1], [0.1, 0.0, 0.0]])
    res_bad_mask = est.identify_inertia(
        omega,
        alpha,
        contact_forces=f_c,
        com_relative_positions_m=r_c,
        geometry_valid_mask=np.ones((T, 1), dtype=bool),
    )
    assert res_bad_mask.status == IdentificationStatus.INVALID_MEASUREMENT
    assert res_bad_mask.inertia_identifiable is False


# ==============================================================================
# Section 4 & Minor: ContactToken & Geometry Findings
# ==============================================================================

def test_p62_3_1_07_contact_token_frames_placeholders_transforms_and_schemas():
    # Explicit UNKNOWN frame preserved even for non-zero position
    tok_explicit_unk = ContactToken(
        finger_id=0, normal_force=2.0, shear_force=(0.1, 0.0), deformation=0.01,
        slip_velocity=(0.0, 0.0), status=ContactStatus.STICKING,
        surface_normal=(0.0, 0.0, 1.0), action_history=(0.0, 0.0, 0.0),
        contact_position=(15.0, 20.0, 5.0),
        coordinate_frame=CoordinateFrame.UNKNOWN,
    )
    assert tok_explicit_unk.coordinate_frame == CoordinateFrame.UNKNOWN
    _, valid_unk = extract_com_relative_lever_arms_m([tok_explicit_unk], com_offset_in_object_mm=(1.0, 1.0, 1.0))
    assert valid_unk.tolist() == [False]

    # Legacy metadata-free [0,0,0] dict remains MISSING even if COM offset supplied later
    legacy_zero_dict = {
        "schema_version": "1.1.0",
        "finger_id": 0,
        "normal_force": 2.0,
        "shear_force": [0.0, 0.0],
        "deformation": 0.01,
        "slip_velocity": [0.0, 0.0],
        "status": "STICKING",
        "surface_normal": [0.0, 0.0, 1.0],
        "action_history": [0.0, 0.0, 0.0],
        "contact_position": [0.0, 0.0, 0.0],
    }
    tok_legacy_zero = ContactToken.from_dict(legacy_zero_dict)
    assert tok_legacy_zero.geometry_validity == GeometryValidity.MISSING

    # Explicit VALID_MEASURED zero dict remains valid
    explicit_zero_dict = {
        **legacy_zero_dict,
        "geometry_validity": "VALID_MEASURED",
        "coordinate_frame": "COM_RELATIVE",
    }
    tok_valid_zero = ContactToken.from_dict(explicit_zero_dict)
    assert tok_valid_zero.geometry_validity == GeometryValidity.VALID_MEASURED

    # Unsupported schema_version, malformed dict position length rejected
    with pytest.raises(ContractViolationError):
        ContactToken.from_dict({**legacy_zero_dict, "schema_version": "2.0.0"})
    with pytest.raises(ContractViolationError):
        ContactToken.from_dict({**legacy_zero_dict, "contact_position": [1.0, 2.0, 3.0, 4.0]})

    # 18D vector cannot accept valid geometry metadata
    with pytest.raises(ContractViolationError):
        ContactToken.from_vector(np.zeros(18), geometry_validity=GeometryValidity.VALID_MEASURED)

    # Translation validation: scalar, wrong-sized, NaN, and reflections rejected
    with pytest.raises(ContractViolationError):
        transform_contact_position((1.0, 2.0, 3.0), CoordinateFrame.OBJECT_ORIGIN, CoordinateFrame.COM_RELATIVE, com_offset_in_object_mm=5.0)
    with pytest.raises(ContractViolationError):
        transform_contact_position((1.0, 2.0, 3.0), CoordinateFrame.OBJECT_ORIGIN, CoordinateFrame.COM_RELATIVE, com_offset_in_object_mm=(float("nan"), 0.0, 0.0))
    with pytest.raises(ContractViolationError):
        transform_contact_position(
            (1.0, 2.0, 3.0),
            CoordinateFrame.WORLD,
            CoordinateFrame.OBJECT_ORIGIN,
            object_origin_world_mm=(0.0, 0.0, 0.0),
            object_rotation_world=np.diag([-1.0, 1.0, 1.0]),
        )

    # Raw extraction: absent position cannot accept VALID_MEASURED; malformed 2-component position -> INVALID
    with pytest.raises(ContractViolationError):
        extract_contact_tokens_from_raw_state(
            np.array([2.0]), np.zeros((1, 2)), np.zeros((1, 2)),
            contact_positions=None, geometry_validities=[GeometryValidity.VALID_MEASURED],
        )
    toks_bad_row = extract_contact_tokens_from_raw_state(
        np.array([2.0]), np.zeros((1, 2)), np.zeros((1, 2)),
        contact_positions=np.array([[1.0, 2.0]]),
    )
    assert toks_bad_row[0].geometry_validity == GeometryValidity.INVALID
