"""AC.33 offline end-to-end validation tests (mocked robot, sensors, RPC, shutdown)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from probe1_3d.franka_contact_touch_diagnostic_ac32s import (
    STAGE_ABORT,
    STAGE_ALIGNMENT,
    STAGE_APPROACH,
    STAGE_COMPLETE,
    STAGE_CONTACT_DETECTION,
    STAGE_CONTACT_HOLD,
    STAGE_CONTROLLED_DESCENT,
    STAGE_SAFE_RETRACTION,
)
from probe1_world_model.phase21_episode_collector import ALLOWED_CONTROLLER_VERSIONS
from probe1_world_model.phase23ac33_offline_harness import (
    AC33_DIAGNOSTIC_CONTROLLER_ID,
    OfflineFaultPlan,
    run_ac33_offline_episode,
    select_ac33_diagnostic_controller,
    validate_ac33_review_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
AC33_CFG_PATH = REPO_ROOT / "Research-003" / "configs" / "phase23ac33_contact_touch_review_01.json"


def test_happy_path_full_sequence_and_verified_rpc_bundle() -> None:
    res = run_ac33_offline_episode()
    assert res.final_stage == STAGE_COMPLETE
    assert res.diagnostic_accepted is True
    assert res.contact_detected is True
    assert res.contact_confirmed is True
    assert res.payload_generated is True
    assert res.artifact_returned is True
    assert res.artifact_integrity_verified is True
    assert res.shutdown_mode == "GRACEFUL"
    assert res.shutdown_lifecycle_complete is True
    assert res.substeps_recorded == res.frames_recorded * 5
    for expected_stage in (
        STAGE_APPROACH,
        STAGE_ALIGNMENT,
        STAGE_CONTROLLED_DESCENT,
        STAGE_CONTACT_DETECTION,
        STAGE_CONTACT_HOLD,
        STAGE_SAFE_RETRACTION,
        STAGE_COMPLETE,
    ):
        assert expected_stage in res.stages_visited


def test_early_and_delayed_contact_complete_safely() -> None:
    r_early = run_ac33_offline_episode(faults=OfflineFaultPlan(contact_mode="early"))
    assert r_early.final_stage == STAGE_COMPLETE and r_early.diagnostic_accepted is True

    r_delayed = run_ac33_offline_episode(faults=OfflineFaultPlan(contact_mode="delayed"))
    assert r_delayed.final_stage == STAGE_COMPLETE and r_delayed.diagnostic_accepted is True


def test_missing_contact_signal_and_invalid_force_abort_fail_closed() -> None:
    r_miss = run_ac33_offline_episode(faults=OfflineFaultPlan(missing_contact_signal_at_step=3))
    assert r_miss.final_stage == STAGE_ABORT
    assert r_miss.diagnostic_accepted is False
    assert "invalid_force_telemetry" in (r_miss.abort_reason or "")

    r_nan = run_ac33_offline_episode(faults=OfflineFaultPlan(invalid_force_at_step=3))
    assert r_nan.final_stage == STAGE_ABORT
    assert r_nan.diagnostic_accepted is False


def test_excessive_force_and_delayed_force_telemetry() -> None:
    r_exc = run_ac33_offline_episode(faults=OfflineFaultPlan(contact_mode="excessive", excessive_force_n=40.0))
    assert r_exc.final_stage == STAGE_ABORT
    assert "force_threshold_abort" in (r_exc.abort_reason or "")

    r_lag = run_ac33_offline_episode(faults=OfflineFaultPlan(contact_mode="normal", force_delay_steps=1))
    assert r_lag.final_stage == STAGE_COMPLETE and r_lag.diagnostic_accepted is True


def test_unexpected_alignment_contact_stops_on_descent_entry() -> None:
    r = run_ac33_offline_episode(faults=OfflineFaultPlan(contact_mode="alignment_unexpected"))
    assert r.final_stage == STAGE_COMPLETE
    assert r.contact_detected is True
    assert r.diagnostic_accepted is True


def test_timestep_jump_invalid_orientation_and_fk_inconsistency_abort() -> None:
    r_dt = run_ac33_offline_episode(faults=OfflineFaultPlan(timestep_jump_at_step=2))
    assert r_dt.final_stage == STAGE_ABORT and "abrupt_timestep_jump" in (r_dt.abort_reason or "")

    r_ori = run_ac33_offline_episode(faults=OfflineFaultPlan(invalid_orientation_at_step=2))
    assert r_ori.final_stage == STAGE_ABORT and r_ori.abort_reason == "invalid_peg_orientation"

    r_fk = run_ac33_offline_episode(faults=OfflineFaultPlan(fk_error_at_step=2))
    assert r_fk.final_stage == STAGE_ABORT and r_fk.abort_reason == "fk_sim_inconsistency_exceeded"


def test_no_contact_envelope_and_contact_timeout_retract_safely() -> None:
    r_none = run_ac33_offline_episode(faults=OfflineFaultPlan(contact_mode="none"))
    assert r_none.final_stage == STAGE_COMPLETE
    assert r_none.contact_detected is False
    assert r_none.diagnostic_accepted is False

    r_timeout = run_ac33_offline_episode(
        ctrl_kwargs={"max_descent_steps": 3, "max_descent_duration_s": 5.0},
        faults=OfflineFaultPlan(contact_mode="none"),
    )
    assert r_timeout.final_stage == STAGE_COMPLETE
    assert r_timeout.termination_reason == "descent_steps_timeout_no_contact"
    assert r_timeout.diagnostic_accepted is False


def test_retraction_artifact_rpc_and_shutdown_failures() -> None:
    r_ret = run_ac33_offline_episode(
        faults=OfflineFaultPlan(contact_mode="delayed", retraction_stall=True, max_steps=35)
    )
    assert r_ret.abort_reason == "retraction_failed_horizon_reached"
    assert r_ret.diagnostic_accepted is False

    r_ser = run_ac33_offline_episode(faults=OfflineFaultPlan(artifact_serialize_fail=True))
    assert r_ser.payload_generated is False and r_ser.artifact_returned is False
    assert r_ser.diagnostic_accepted is False

    r_rpc = run_ac33_offline_episode(faults=OfflineFaultPlan(rpc_transport_fail=True))
    assert r_rpc.payload_generated is True and r_rpc.artifact_returned is False
    assert r_rpc.artifact_integrity_verified is False and r_rpc.diagnostic_accepted is False

    r_sd = run_ac33_offline_episode(faults=OfflineFaultPlan(shutdown_incomplete=True))
    assert r_sd.shutdown_mode == "SHUTDOWN_INCOMPLETE"
    assert r_sd.shutdown_lifecycle_complete is False
    assert r_sd.artifact_integrity_verified is True


def test_runner_selection_fails_closed_with_no_implicit_fallback() -> None:
    assert AC33_DIAGNOSTIC_CONTROLLER_ID not in ALLOWED_CONTROLLER_VERSIONS
    with pytest.raises(ValueError):
        select_ac33_diagnostic_controller(requested_controller_id=AC33_DIAGNOSTIC_CONTROLLER_ID, diagnostic_mode=False)
    with pytest.raises(ValueError):
        select_ac33_diagnostic_controller(requested_controller_id="probe1_controller_v2_1", diagnostic_mode=True)


def test_ac33_review_config_is_non_executable_with_14_null_params() -> None:
    cfg = json.loads(AC33_CFG_PATH.read_text(encoding="utf-8"))
    assert cfg["status"] == "READY_FOR_OWNER_REVIEW"
    assert cfg["executable"] is False
    assert cfg["owner_approved"] is False
    assert cfg["training_permitted"] == 0
    assert cfg["persistence_enabled"] == 0
    assert cfg["execution_authorized"] == 0
    ok, errs = validate_ac33_review_config(cfg)
    assert ok is False
    assert sum(1 for e in errs if e.startswith("unapproved_null_parameter:")) == 14
    with pytest.raises(ValueError):
        select_ac33_diagnostic_controller(
            requested_controller_id=AC33_DIAGNOSTIC_CONTROLLER_ID,
            diagnostic_mode=True,
            config=cfg,
        )
