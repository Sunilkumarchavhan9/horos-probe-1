"""P62.3.2 regression tests for compliance legacy-field integrity and ContactToken.from_dict frame parity."""

import numpy as np
import pytest

from world_model_vnext import (
    ActivePhysicalProbingEstimator,
    ContactStatus,
    ContactToken,
    CoordinateFrame,
    GeometryValidity,
    IdentificationStatus,
    extract_com_relative_lever_arms_m,
)


def _base_tangential_inputs():
    return {
        "normal_forces": np.array([10.0], dtype=np.float32),
        "shear_forces": np.array([[3.0, 0.0]], dtype=np.float32),
        "displacements": np.array([[1.0, 0.0]], dtype=np.float32),
        "contact_mask": np.array([True], dtype=bool),
        "slip_velocities": np.array([[0.0, 0.0]], dtype=np.float32),
    }


def _make_base_token_payload(**overrides):
    payload = {
        "schema_version": "1.1.0",
        "finger_id": 0,
        "normal_force": 8.0,
        "shear_force": [1.5, 0.0],
        "deformation": 0.4,
        "slip_velocity": [0.0, 0.0],
        "status": "STICKING",
        "surface_normal": [0.0, 0.0, 1.0],
        "action_history": [0.0, 0.0, 0.0],
        "sensor_confidence": 0.95,
        "contact_position": [10.0, 0.0, 0.0],
        "geometry_validity": GeometryValidity.VALID_MEASURED.value,
    }
    payload.update(overrides)
    return payload


class TestP6232ComplianceLegacyConsistency:
    """Verifies legacy kc_est/kc_identifiable/kc_sigma match has_prev_step and compliance_results."""

    def test_both_measured_priors_identify_compliance_and_legacy_fields(self):
        est = ActivePhysicalProbingEstimator(nominal_compliance_n_per_mm=2.0)
        res = est.estimate_tangential_path(
            **_base_tangential_inputs(),
            prev_shear_forces=np.array([[1.0, 0.0]], dtype=np.float32),
            measured_deformations=np.array([[1.0, 0.0]], dtype=np.float32),
            prev_measured_deformations=np.array([[0.5, 0.0]], dtype=np.float32),
        )
        assert bool(res.compliance_identifiable[0]) is True
        assert res.local_compliances[0] == pytest.approx(4.0, abs=1e-5)
        assert res.compliance_uncertainties[0] < 1.0
        assert res.compliance_results[0].status == IdentificationStatus.IDENTIFIED
        assert res.compliance_results[0].value == pytest.approx(4.0, abs=1e-5)

    def test_prev_shear_only_with_measured_deformations_reproduces_bug_fix(self):
        # Prior to P62.3.2, shear_forces=[3,0], prev_shear_forces=None -> delta_fs=0,
        # whereas prev_shear_forces=[0,0] with measured_deformations=[1,0] and
        # prev_measured_deformations=None gave delta_fs=3.0 / delta_def=1.0 -> 3.0 and kc_identifiable=True
        # while compliance_results[0] was UNIDENTIFIABLE.
        est = ActivePhysicalProbingEstimator(nominal_compliance_n_per_mm=2.0)
        res = est.estimate_tangential_path(
            **_base_tangential_inputs(),
            prev_shear_forces=np.array([[0.0, 0.0]], dtype=np.float32),
            measured_deformations=np.array([[1.0, 0.0]], dtype=np.float32),
            prev_measured_deformations=None,
        )
        assert bool(res.compliance_identifiable[0]) is False
        assert res.local_compliances[0] == pytest.approx(2.0, abs=1e-6)
        assert res.compliance_uncertainties[0] == pytest.approx(1.0, abs=1e-6)
        assert res.compliance_results[0].status == IdentificationStatus.UNIDENTIFIABLE
        assert res.compliance_results[0].value is None

    def test_prev_measured_deformations_only_without_prev_shear_remains_nominal(self):
        est = ActivePhysicalProbingEstimator(nominal_compliance_n_per_mm=2.0)
        res = est.estimate_tangential_path(
            **_base_tangential_inputs(),
            prev_shear_forces=None,
            measured_deformations=np.array([[1.0, 0.0]], dtype=np.float32),
            prev_measured_deformations=np.array([[0.5, 0.0]], dtype=np.float32),
        )
        assert bool(res.compliance_identifiable[0]) is False
        assert res.local_compliances[0] == pytest.approx(2.0, abs=1e-6)
        assert res.compliance_uncertainties[0] == pytest.approx(1.0, abs=1e-6)
        assert res.compliance_results[0].status == IdentificationStatus.UNIDENTIFIABLE
        assert res.compliance_results[0].value is None

    def test_both_measured_priors_missing_remains_nominal(self):
        est = ActivePhysicalProbingEstimator(nominal_compliance_n_per_mm=2.0)
        res = est.estimate_tangential_path(
            **_base_tangential_inputs(),
            prev_shear_forces=None,
            measured_deformations=np.array([[1.0, 0.0]], dtype=np.float32),
            prev_measured_deformations=None,
        )
        assert bool(res.compliance_identifiable[0]) is False
        assert res.local_compliances[0] == pytest.approx(2.0, abs=1e-6)
        assert res.compliance_uncertainties[0] == pytest.approx(1.0, abs=1e-6)
        assert res.compliance_results[0].status == IdentificationStatus.UNIDENTIFIABLE
        assert res.compliance_results[0].value is None

    def test_both_commanded_priors_give_fallback_status_and_legacy_increment(self):
        est = ActivePhysicalProbingEstimator(nominal_compliance_n_per_mm=2.0)
        res = est.estimate_tangential_path(
            **_base_tangential_inputs(),
            prev_shear_forces=np.array([[1.0, 0.0]], dtype=np.float32),
            prev_displacements=np.array([[0.5, 0.0]], dtype=np.float32),
        )
        assert bool(res.compliance_identifiable[0]) is True
        assert res.local_compliances[0] == pytest.approx(4.0, abs=1e-5)
        assert res.compliance_uncertainties[0] < 1.0
        assert res.compliance_results[0].status == IdentificationStatus.PRIOR_OR_FALLBACK
        assert res.compliance_results[0].value == pytest.approx(4.0, abs=1e-5)

    def test_partial_commanded_priors_remain_nominal_and_unidentifiable(self):
        est = ActivePhysicalProbingEstimator(nominal_compliance_n_per_mm=2.0)
        res_shear_only = est.estimate_tangential_path(
            **_base_tangential_inputs(),
            prev_shear_forces=np.array([[0.0, 0.0]], dtype=np.float32),
            prev_displacements=None,
        )
        assert bool(res_shear_only.compliance_identifiable[0]) is False
        assert res_shear_only.local_compliances[0] == pytest.approx(2.0, abs=1e-6)
        assert res_shear_only.compliance_uncertainties[0] == pytest.approx(1.0, abs=1e-6)
        assert res_shear_only.compliance_results[0].status == IdentificationStatus.UNIDENTIFIABLE
        assert res_shear_only.compliance_results[0].value is None

        res_disp_only = est.estimate_tangential_path(
            **_base_tangential_inputs(),
            prev_shear_forces=None,
            prev_displacements=np.array([[0.5, 0.0]], dtype=np.float32),
        )
        assert bool(res_disp_only.compliance_identifiable[0]) is False
        assert res_disp_only.local_compliances[0] == pytest.approx(2.0, abs=1e-6)
        assert res_disp_only.compliance_uncertainties[0] == pytest.approx(1.0, abs=1e-6)
        assert res_disp_only.compliance_results[0].status == IdentificationStatus.UNIDENTIFIABLE
        assert res_disp_only.compliance_results[0].value is None

    def test_single_snapshot_without_any_priors_remains_nominal(self):
        est = ActivePhysicalProbingEstimator(nominal_compliance_n_per_mm=2.5)
        res = est.estimate_tangential_path(**_base_tangential_inputs())
        assert bool(res.compliance_identifiable[0]) is False
        assert res.local_compliances[0] == pytest.approx(2.5, abs=1e-6)
        assert res.compliance_uncertainties[0] == pytest.approx(1.0, abs=1e-6)
        assert res.compliance_results[0].status == IdentificationStatus.UNIDENTIFIABLE
        assert res.compliance_results[0].value is None

    def test_legacy_fields_never_report_identifiable_when_compliance_results_unidentifiable(self):
        est = ActivePhysicalProbingEstimator(nominal_compliance_n_per_mm=2.0)
        partial_cases = [
            {"prev_shear_forces": np.array([[0.0, 0.0]], dtype=np.float32)},
            {
                "prev_shear_forces": np.array([[0.0, 0.0]], dtype=np.float32),
                "measured_deformations": np.array([[1.0, 0.0]], dtype=np.float32),
            },
            {
                "measured_deformations": np.array([[1.0, 0.0]], dtype=np.float32),
                "prev_measured_deformations": np.array([[0.2, 0.0]], dtype=np.float32),
            },
            {"prev_displacements": np.array([[0.2, 0.0]], dtype=np.float32)},
        ]
        for extra in partial_cases:
            res = est.estimate_tangential_path(**_base_tangential_inputs(), **extra)
            assert res.compliance_results[0].status == IdentificationStatus.UNIDENTIFIABLE
            assert bool(res.compliance_identifiable[0]) is False
            assert res.local_compliances[0] == pytest.approx(2.0, abs=1e-6)
            assert res.compliance_uncertainties[0] == pytest.approx(1.0, abs=1e-6)


class TestP6232ContactTokenFromDictFrameParity:
    """Verifies ContactToken.from_dict delegates omitted coordinate_frame resolution to __post_init__."""

    def test_direct_construction_and_from_dict_equivalence(self):
        direct_zero = ContactToken(
            finger_id=0,
            normal_force=8.0,
            shear_force=(1.5, 0.0),
            deformation=0.4,
            slip_velocity=(0.0, 0.0),
            status=ContactStatus.STICKING,
            surface_normal=(0.0, 0.0, 1.0),
            action_history=(0.0, 0.0, 0.0),
            sensor_confidence=0.95,
            contact_position=(0.0, 0.0, 0.0),
            geometry_validity=GeometryValidity.VALID_MEASURED,
        )
        dict_zero = ContactToken.from_dict(
            _make_base_token_payload(
                contact_position=[0.0, 0.0, 0.0],
                geometry_validity=GeometryValidity.VALID_MEASURED.value,
            )
        )
        assert dict_zero == direct_zero

        direct_nonzero = ContactToken(
            finger_id=0,
            normal_force=8.0,
            shear_force=(1.5, 0.0),
            deformation=0.4,
            slip_velocity=(0.0, 0.0),
            status=ContactStatus.STICKING,
            surface_normal=(0.0, 0.0, 1.0),
            action_history=(0.0, 0.0, 0.0),
            sensor_confidence=0.95,
            contact_position=(10.0, 0.0, 0.0),
            geometry_validity=GeometryValidity.VALID_MEASURED,
        )
        dict_nonzero = ContactToken.from_dict(
            _make_base_token_payload(
                contact_position=[10.0, 0.0, 0.0],
                geometry_validity=GeometryValidity.VALID_MEASURED.value,
            )
        )
        assert dict_nonzero == direct_nonzero

    def test_zero_valid_measured_with_omitted_frame_resolves_to_unknown(self):
        tok = ContactToken.from_dict(
            _make_base_token_payload(
                contact_position=[0.0, 0.0, 0.0],
                geometry_validity=GeometryValidity.VALID_MEASURED.value,
            )
        )
        assert tok.coordinate_frame == CoordinateFrame.UNKNOWN
        assert tok.geometry_validity == GeometryValidity.VALID_MEASURED

    def test_nonzero_valid_measured_with_omitted_frame_resolves_to_object_origin(self):
        tok = ContactToken.from_dict(
            _make_base_token_payload(
                contact_position=[12.0, -3.0, 4.0],
                geometry_validity=GeometryValidity.VALID_MEASURED.value,
            )
        )
        assert tok.coordinate_frame == CoordinateFrame.OBJECT_ORIGIN
        assert tok.has_valid_geometry is True

    def test_explicit_unknown_preserved(self):
        tok = ContactToken.from_dict(
            _make_base_token_payload(
                contact_position=[12.0, -3.0, 4.0],
                geometry_validity=GeometryValidity.VALID_MEASURED.value,
                coordinate_frame=CoordinateFrame.UNKNOWN.value,
            )
        )
        assert tok.coordinate_frame == CoordinateFrame.UNKNOWN
        assert tok.geometry_validity == GeometryValidity.VALID_MEASURED

    def test_explicit_object_origin_on_zero_position_preserved(self):
        tok = ContactToken.from_dict(
            _make_base_token_payload(
                contact_position=[0.0, 0.0, 0.0],
                geometry_validity=GeometryValidity.VALID_MEASURED.value,
                coordinate_frame=CoordinateFrame.OBJECT_ORIGIN.value,
            )
        )
        assert tok.coordinate_frame == CoordinateFrame.OBJECT_ORIGIN
        assert tok.has_valid_geometry is True

    def test_missing_and_invalid_geometry_resolve_to_unknown(self):
        tok_missing = ContactToken.from_dict(
            _make_base_token_payload(
                contact_position=[5.0, 1.0, 0.0],
                geometry_validity=GeometryValidity.MISSING.value,
            )
        )
        assert tok_missing.coordinate_frame == CoordinateFrame.UNKNOWN
        assert tok_missing.has_valid_geometry is False

        tok_invalid = ContactToken.from_dict(
            _make_base_token_payload(
                contact_position=[5.0, 1.0, 0.0],
                geometry_validity=GeometryValidity.INVALID.value,
            )
        )
        assert tok_invalid.coordinate_frame == CoordinateFrame.UNKNOWN
        assert tok_invalid.has_valid_geometry is False

    def test_zero_valid_measured_with_omitted_frame_excluded_from_com_lever_arms(self):
        tok = ContactToken.from_dict(
            _make_base_token_payload(
                contact_position=[0.0, 0.0, 0.0],
                geometry_validity=GeometryValidity.VALID_MEASURED.value,
            )
        )
        arms_m, valid_mask = extract_com_relative_lever_arms_m(
            [tok],
            com_offset_in_object_mm=(5.0, 0.0, 0.0),
        )
        assert bool(valid_mask[0]) is False
        assert np.allclose(arms_m[0], np.zeros(3, dtype=np.float64))
