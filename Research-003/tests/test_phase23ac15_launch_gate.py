"""Phase 2.3AC.15 — Offline launch authorization gate tests (no Modal/GPU/Isaac Sim launch)."""

from __future__ import annotations

from probe1_3d.modal_sim_infra import NvidiaEulaAcceptanceRecord
from probe1_world_model.phase23ac15_launch_gate import (
    build_diagnostic_launch_command,
    evaluate_ac15_launch_gate,
)


def _gate_map(report):
    return {g["gate_id"]: g["status"] for g in report["gates"]}


def test_default_launch_gate_is_blocked_even_when_ac14_preflight_passes() -> None:
    report = evaluate_ac15_launch_gate(modal_sdk_available=False)
    assert report["decision"] == "BLOCKED"
    assert report["preflight_decision"] == "READY_FOR_OWNER_AUTHORIZATION"
    assert report["live_execution_occurred"] is False
    assert report["training_permitted"] == 0
    assert report["execution_authorized"] == 0
    assert report["persistence_enabled"] == 0

    gm = _gate_map(report)
    assert gm["ac14_offline_preflight"] == "PASS"
    assert gm["diagnostic_only_boundaries"] == "PASS"
    assert gm["pinned_modal_image_id"] == "BLOCKED"
    assert gm["modal_sdk_available"] == "BLOCKED"
    assert gm["ngc_secret_confirmed"] == "BLOCKED"
    assert gm["nvidia_eula_acceptance"] == "BLOCKED"
    assert gm["explicit_owner_authorization"] == "BLOCKED"


def test_passing_prerequisites_without_owner_authorization_still_block() -> None:
    eula = NvidiaEulaAcceptanceRecord(
        accepted=True,
        approver_identity="owner@horoslab.org",
        accepted_at_utc="2026-12-31T10:00:00Z",
    )
    report = evaluate_ac15_launch_gate(
        owner_authorized=False,
        execution_authorized=0,
        pinned_modal_image_id="im-test-pinned-123",
        eula_record=eula,
        approver_identity="owner@horoslab.org",
        ngc_secret_confirmed=True,
        modal_sdk_available=True,
    )
    assert report["decision"] == "BLOCKED"
    gm = _gate_map(report)
    assert gm["explicit_owner_authorization"] == "BLOCKED"
    assert gm["nvidia_eula_acceptance"] == "PASS"


def test_training_or_persistence_enabled_blocks_diagnostic_launch() -> None:
    for kwargs in ({"training_permitted": 1}, {"persistence_enabled": 1}):
        report = evaluate_ac15_launch_gate(modal_sdk_available=True, **kwargs)
        assert report["decision"] == "BLOCKED"
        assert _gate_map(report)["diagnostic_only_boundaries"] == "FAIL"


def test_all_prerequisites_plus_explicit_authorization_yield_ready_without_launching() -> None:
    eula = NvidiaEulaAcceptanceRecord(
        accepted=True,
        approver_identity="owner@horoslab.org",
        accepted_at_utc="2026-12-31T10:00:00Z",
    )
    report = evaluate_ac15_launch_gate(
        owner_authorized=True,
        execution_authorized=1,
        pinned_modal_image_id="im-test-pinned-123",
        eula_record=eula,
        approver_identity="owner@horoslab.org",
        ngc_secret_confirmed=True,
        modal_sdk_available=True,
    )
    assert report["decision"] == "READY_FOR_OWNER_AUTHORIZATION"
    assert report["live_execution_occurred"] is False
    assert report["blockers"] == []


def test_launch_command_template_enforces_diagnostic_only_and_no_persistence() -> None:
    cmd = build_diagnostic_launch_command()
    assert "--diagnostic-mode" in cmd
    assert "--max-control-steps" in cmd
    assert "200" in cmd
    assert "probe1_controller_v2_1" in cmd
    assert "p16_nominal_approach_v2_00" in cmd
    assert "--approve-remote-artifact-write" not in cmd
