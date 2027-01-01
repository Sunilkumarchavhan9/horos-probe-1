"""Phase 2.3AC.15 — Offline launch authorization gate tests (no Modal/GPU/Isaac Sim launch)."""

from __future__ import annotations

from probe1_3d.modal_sim_infra import NvidiaEulaAcceptanceRecord
from probe1_world_model.phase23ac15_launch_gate import (
    build_diagnostic_launch_command,
    evaluate_ac15_launch_gate,
)


def _gate_map(report):
    return {g["gate_id"]: g["status"] for g in report["gates"]}


def test_default_launch_gate_is_blocked_even_when_ac14_preflight_passes(monkeypatch) -> None:
    monkeypatch.delenv("HOROS_USE_NGC_RUNTIME_SECRET", raising=False)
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
    assert gm["ngc_secret_confirmed"] == "PASS"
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


def test_ngc_env_unset_empty_and_zero_do_not_require_secret(monkeypatch) -> None:
    for val in (None, "", "0"):
        if val is None:
            monkeypatch.delenv("HOROS_USE_NGC_RUNTIME_SECRET", raising=False)
        else:
            monkeypatch.setenv("HOROS_USE_NGC_RUNTIME_SECRET", val)
        report = evaluate_ac15_launch_gate(ngc_secret_confirmed=False, modal_sdk_available=True)
        gm = _gate_map(report)
        assert gm["ngc_secret_confirmed"] == "PASS"
        # Unrelated prerequisites must still block launch.
        assert report["decision"] == "BLOCKED"
        assert gm["nvidia_eula_acceptance"] == "BLOCKED"
        assert gm["explicit_owner_authorization"] == "BLOCKED"


def test_ngc_env_one_requires_confirmed_secret(monkeypatch) -> None:
    monkeypatch.setenv("HOROS_USE_NGC_RUNTIME_SECRET", "1")
    eula = NvidiaEulaAcceptanceRecord(
        accepted=True,
        approver_identity="owner@horoslab.org",
        accepted_at_utc="2026-12-31T10:00:00Z",
    )
    ok = evaluate_ac15_launch_gate(
        owner_authorized=True,
        execution_authorized=1,
        pinned_modal_image_id="im-test-pinned-123",
        eula_record=eula,
        approver_identity="owner@horoslab.org",
        ngc_secret_confirmed=True,
        modal_sdk_available=True,
    )
    assert ok["decision"] == "READY_FOR_OWNER_AUTHORIZATION"
    assert _gate_map(ok)["ngc_secret_confirmed"] == "PASS"

    for secret_state in (False, None):
        blocked = evaluate_ac15_launch_gate(
            owner_authorized=True,
            execution_authorized=1,
            pinned_modal_image_id="im-test-pinned-123",
            eula_record=eula,
            approver_identity="owner@horoslab.org",
            ngc_secret_confirmed=secret_state,
            modal_sdk_available=True,
        )
        assert blocked["decision"] == "BLOCKED"
        assert _gate_map(blocked)["ngc_secret_confirmed"] == "BLOCKED"


def test_ngc_env_invalid_value_fails_closed(monkeypatch) -> None:
    monkeypatch.setenv("HOROS_USE_NGC_RUNTIME_SECRET", "true")
    report = evaluate_ac15_launch_gate(ngc_secret_confirmed=True, modal_sdk_available=True)
    assert report["decision"] == "BLOCKED"
    assert _gate_map(report)["ngc_secret_confirmed"] == "FAIL"

