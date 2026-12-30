"""Phase 2.3AC.9 regression tests for proposed safety threshold checks and fail-closed boundaries."""

from __future__ import annotations

import math

from probe1_world_model.phase23ac8_qualification_spec import (
    PHASE23AC8_QUALIFICATION_SPEC,
    check_altitude_error,
    check_contact_force,
    check_insertion_depth,
)


def test_proposed_thresholds_remain_unapproved() -> None:
    pending = PHASE23AC8_QUALIFICATION_SPEC.owner_approval_pending_thresholds()
    assert pending == [
        "min_required_insertion_depth_m",
        "approved_min_stable_insertion_frames",
        "max_allowed_contact_force_n",
        "approved_sustained_force_min_duration_s",
        "max_allowed_peak_contact_force_n",
        "max_allowed_force_impulse_ns",
        "max_allowed_altitude_error_m",
    ]
    summary = PHASE23AC8_QUALIFICATION_SPEC.proposed_thresholds_summary()
    for key in ("min_required_insertion_depth_m", "max_allowed_contact_force_n", "max_allowed_altitude_error_m"):
        assert key in pending
        assert summary[key]["status"] == "REQUIRES_OWNER_APPROVAL"
    assert summary["min_required_insertion_depth_m"]["proposed_value"] == 0.0175
    assert summary["max_allowed_contact_force_n"]["proposed_value"] == 25.0
    assert summary["max_allowed_altitude_error_m"]["proposed_value"] == 0.050


def test_insertion_depth_boundaries_and_invalid() -> None:
    # Exact threshold passes.
    r_eq = check_insertion_depth(0.0175, min_required_depth_m=0.0175)
    assert r_eq["valid"] is True and r_eq["passed"] is True
    # ep01 rim graze (0.1842 mm) fails.
    r_graze = check_insertion_depth(0.0348158, min_required_depth_m=0.0175)
    assert r_graze["valid"] is True and r_graze["passed"] is False
    assert r_graze["reason"] == "insufficient_insertion_depth"
    # Over-penetration past hole floor fails closed.
    r_floor = check_insertion_depth(-0.005, min_required_depth_m=0.0175)
    assert r_floor["valid"] is False and r_floor["passed"] is False
    assert r_floor["reason"] == "floor_over_penetration"
    # NaN fails closed.
    r_nan = check_insertion_depth(math.nan, min_required_depth_m=0.0175)
    assert r_nan["valid"] is False and r_nan["passed"] is False


def test_contact_force_boundaries_and_invalid() -> None:
    # Exact boundary passes.
    r_eq = check_contact_force([25.0, 0.0, 0.0], max_allowed_force_n=25.0)
    assert r_eq["valid"] is True and r_eq["passed"] is True
    # ep01 peak impulse fails.
    r_spike = check_contact_force([0.0, 0.0, 496.8504], max_allowed_force_n=25.0)
    assert r_spike["valid"] is True and r_spike["passed"] is False
    assert r_spike["reason"] == "contact_force_exceeded"
    # Missing or NaN fails closed.
    assert check_contact_force(None, max_allowed_force_n=25.0)["valid"] is False
    assert check_contact_force([0.0, math.inf, 0.0], max_allowed_force_n=25.0)["valid"] is False


def test_altitude_error_boundaries_and_invalid() -> None:
    r_eq = check_altitude_error(0.125, 0.075, max_allowed_error_m=0.050)
    assert r_eq["valid"] is True and r_eq["passed"] is True
    r_hi = check_altitude_error(0.126, 0.075, max_allowed_error_m=0.050)
    assert r_hi["valid"] is True and r_hi["passed"] is False
    assert r_hi["reason"] == "altitude_error_exceeded"
    r_nan = check_altitude_error(math.nan, 0.075, max_allowed_error_m=0.050)
    assert r_nan["valid"] is False and r_nan["passed"] is False
