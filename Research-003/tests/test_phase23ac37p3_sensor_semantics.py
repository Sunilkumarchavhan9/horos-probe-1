"""AC.37P3 deterministic offline tests for contact sensor semantics & 500 Hz integrity."""

from __future__ import annotations

import numpy as np
import pytest

from probe1_3d.contact_sensor_ac37p3 import (
    SENSOR_FIXTURE_CASES,
    WALL_FILTER_NAMES,
    classify_contact_state,
    compute_linear_contact_force_accounting,
    validate_500hz_substep_stream,
)


def test_complete_normal_and_friction_resultant_accounting() -> None:
    normal = np.zeros((1, 1, 4, 3), dtype=np.float64)
    friction = np.zeros((1, 1, 4, 3), dtype=np.float64)
    normal[0, 0, 0] = [0.0, 0.0, 10.0]
    friction[0, 0, 0] = [-2.5, 0.0, 0.0]
    normal[0, 0, 2] = [0.0, 3.0, 0.0]
    friction[0, 0, 2] = [0.0, 0.0, -0.5]

    res = compute_linear_contact_force_accounting(
        force_matrix_w=normal,
        friction_forces_w=friction,
    )
    assert res["passed"] is True
    assert res["status"] == "COMPLETE_LINEAR_FORCE"
    assert res["net_normal_force_n"] == pytest.approx([0.0, 3.0, 10.0])
    assert res["net_friction_force_n"] == pytest.approx([-2.5, 0.0, -0.5])
    assert res["net_resultant_force_n"] == pytest.approx([-2.5, 3.0, 9.5])
    assert res["per_wall_forces_n"]["wall_pos_x"]["resultant_n"] == pytest.approx([-2.5, 0.0, 10.0])
    assert res["per_wall_forces_n"]["wall_pos_y"]["resultant_n"] == pytest.approx([0.0, 3.0, -0.5])
    assert res["torque_available"] is False
    assert res["wrench_6d_available"] is False
    assert list(res["per_wall_forces_n"].keys()) == list(WALL_FILTER_NAMES)


def test_missing_friction_never_defaults_to_zero_and_fails_closed() -> None:
    normal = np.zeros((1, 1, 4, 3), dtype=np.float64)
    normal[0, 0, 0] = [0.0, 0.0, 5.0]

    res = compute_linear_contact_force_accounting(
        force_matrix_w=normal,
        friction_forces_w=None,
        require_resultant=True,
    )
    assert res["passed"] is False
    assert res["status"] == "INCOMPLETE_FORCE_TELEMETRY"
    assert res["normal_available"] is True
    assert res["friction_available"] is False
    assert res["resultant_available"] is False
    assert res["net_resultant_force_n"] is None
    assert res["per_wall_forces_n"]["wall_pos_x"]["friction_n"] is None
    assert res["per_wall_forces_n"]["wall_pos_x"]["resultant_n"] is None


def test_missing_normal_shape_mismatch_and_nonfinite_fail_closed() -> None:
    bad_nan = np.zeros((1, 1, 4, 3), dtype=np.float64)
    bad_nan[0, 0, 1, 2] = float("nan")
    zeros = np.zeros((1, 1, 4, 3), dtype=np.float64)

    r1 = compute_linear_contact_force_accounting(force_matrix_w=None, friction_forces_w=zeros)
    assert r1["passed"] is False
    r2 = compute_linear_contact_force_accounting(force_matrix_w=bad_nan, friction_forces_w=zeros)
    assert r2["passed"] is False
    r3 = compute_linear_contact_force_accounting(
        force_matrix_w=zeros,
        friction_forces_w=np.zeros((1, 1, 3, 3), dtype=np.float64),
    )
    assert r3["passed"] is False


def test_contact_capacity_truncation_fails_closed() -> None:
    zeros = np.zeros((1, 1, 4, 3), dtype=np.float64)
    res = compute_linear_contact_force_accounting(
        force_matrix_w=zeros,
        friction_forces_w=zeros,
        max_reported_contacts_per_prim=8,
        observed_contact_count=12,
    )
    assert res["passed"] is False
    assert any("truncation" in e for e in res["errors"])


def test_contact_shell_pair_not_confused_with_load_bearing_contact() -> None:
    shell_only = classify_contact_state(
        contact_pair_generated=True,
        surface_separation_m=0.0004,
        resultant_force_norm_n=0.0,
    )
    assert shell_only["state"] == "CONTACT_SHELL_PAIR_ONLY"
    assert shell_only["load_bearing_contact"] is False
    assert shell_only["penetration_detected"] is False

    real_touch = classify_contact_state(
        contact_pair_generated=True,
        surface_separation_m=-0.00005,
        resultant_force_norm_n=2.1,
    )
    assert real_touch["state"] == "LOAD_BEARING_CONTACT"
    assert real_touch["load_bearing_contact"] is True
    assert real_touch["penetration_detected"] is True


def test_500hz_stream_validator_detects_downsample_repeat_and_disorder() -> None:
    good = [
        {"timestamp_ns": (i + 1) * 2_000_000, "normal_available": True, "friction_available": True}
        for i in range(10)
    ]
    assert validate_500hz_substep_stream(good, expected_control_steps=2)["valid_500hz_stream"] is True

    # Downsampled to 100 Hz (only 2 samples instead of 10)
    assert validate_500hz_substep_stream(good[:2], expected_control_steps=2)["valid_500hz_stream"] is False

    # Repeated timestamp
    rep = list(good)
    rep[3] = dict(rep[2])
    assert any("repeated" in e for e in validate_500hz_substep_stream(rep, expected_control_steps=2)["errors"])

    # Out-of-order timestamp
    ooo = list(good)
    ooo[4], ooo[5] = ooo[5], ooo[4]
    assert any("out-of-order" in e for e in validate_500hz_substep_stream(ooo, expected_control_steps=2)["errors"])

    # Missing friction stream
    no_fric = [dict(s, friction_available=False) for s in good]
    assert any("friction" in e for e in validate_500hz_substep_stream(no_fric, expected_control_steps=2)["errors"])


def test_isolated_fixture_cases_cover_all_six_scenarios() -> None:
    ids = [c.case_id for c in SENSOR_FIXTURE_CASES]
    assert len(ids) == 6
    assert "case_01_no_contact" in ids
    assert "case_04_controlled_tangential_friction" in ids
    assert "case_06_multiple_filtered_wall_partners" in ids
