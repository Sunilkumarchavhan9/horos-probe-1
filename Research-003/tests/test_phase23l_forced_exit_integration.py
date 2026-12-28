"""Phase 2.3L integration tests: end-to-end --allow-forced-exit propagation & subprocess boundary."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import modal_sim_app  # noqa: E402


def _make_clean_report() -> Dict[str, Any]:
    return {
        "status": "QUALIFIED",
        "kind": "NEUTRAL_PHYSICS_ONLY_QUALIFICATION",
        "task_controller_invoked": False,
        "physics_substeps_executed": 25,
        "forced_exit_requested": False,
        "shutdown_info": {"shutdown_ok": True, "shutdown_timed_out": False},
        "verdicts": {
            "ISAAC_SIM_RUNTIME_READY": True,
            "FRANKA_SCENE_READY": True,
            "FRANKA_BACKEND_READY": True,
            "PHYSICS_SMOKE_TEST_READY": True,
            "TELEMETRY_LIVE_VERIFIED": True,
            "CLEAN_SHUTDOWN_VERIFIED": True,
            "BOUNDED_SHUTDOWN_FORCED_EXIT": False,
        },
    }


def _make_forced_exit_report() -> Dict[str, Any]:
    return {
        "status": "PHYSICS_QUALIFIED_WITH_FORCED_EXIT",
        "kind": "NEUTRAL_PHYSICS_ONLY_QUALIFICATION",
        "task_controller_invoked": False,
        "physics_substeps_executed": 25,
        "forced_exit_requested": True,
        "shutdown_info": {"shutdown_ok": False, "shutdown_timed_out": True},
        "verdicts": {
            "ISAAC_SIM_RUNTIME_READY": True,
            "FRANKA_SCENE_READY": True,
            "FRANKA_BACKEND_READY": True,
            "PHYSICS_SMOKE_TEST_READY": True,
            "TELEMETRY_LIVE_VERIFIED": True,
            "CLEAN_SHUTDOWN_VERIFIED": False,
            "BOUNDED_SHUTDOWN_FORCED_EXIT": True,
        },
    }


def test_build_modal_worker_command_propagates_allow_forced_exit_flag() -> None:
    cmd_default, _, _ = modal_sim_app.build_modal_worker_command(
        job_id="p23l-def",
        job_kind="phase23_live_qualification",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="",
        approver_identity="owner",
        eula_accepted_at="2026-12-28T09:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
    )
    assert "--allow-forced-exit" not in cmd_default

    cmd_opt_in, _, _ = modal_sim_app.build_modal_worker_command(
        job_id="p23l-opt",
        job_kind="phase23_live_qualification",
        isaaclab_repo="/opt/IsaacLab",
        output_dir="",
        approver_identity="owner",
        eula_accepted_at="2026-12-28T09:00:00Z",
        eula_version="NVIDIA-Isaac-Sim-5.1.0-EULA",
        eula_source="cli_explicit_flag",
        allow_forced_exit=True,
    )
    assert "--allow-forced-exit" in cmd_opt_in


def test_classification_matrix_separates_qualified_forced_exit_and_blocked() -> None:
    # 1. Clean 6/6 -> QUALIFIED
    assert modal_sim_app.classify_phase23_result(_make_clean_report(), allow_forced_exit=False) == ("QUALIFIED", [])
    assert modal_sim_app.classify_phase23_result(_make_clean_report(), allow_forced_exit=True) == ("QUALIFIED", [])

    # 2. Forced exit with opt-in -> PHYSICS_QUALIFIED_WITH_FORCED_EXIT
    cls, errs = modal_sim_app.classify_phase23_result(_make_forced_exit_report(), allow_forced_exit=True)
    assert cls == "PHYSICS_QUALIFIED_WITH_FORCED_EXIT" and errs == []

    # 3. Strict graceful validator STILL rejects forced-exit report
    ok_clean, clean_errs = modal_sim_app.validate_phase23_inline_report(_make_forced_exit_report())
    assert ok_clean is False and len(clean_errs) >= 1

    # 4. Forced exit WITHOUT opt-in -> BLOCKED
    cls_no, _ = modal_sim_app.classify_phase23_result(_make_forced_exit_report(), allow_forced_exit=False)
    assert cls_no == "BLOCKED"

    # 5. Missing, malformed, incomplete substeps, controller invoked, misrepresented shutdown -> BLOCKED
    for bad in (
        None,
        {},
        dict(_make_forced_exit_report(), physics_substeps_executed=24),
        dict(_make_forced_exit_report(), task_controller_invoked=True),
        dict(_make_forced_exit_report(), forced_exit_requested=False),
        dict(_make_forced_exit_report(), verdicts={**_make_forced_exit_report()["verdicts"], "CLEAN_SHUTDOWN_VERIFIED": True}),
        dict(_make_forced_exit_report(), shutdown_info={"shutdown_ok": True, "shutdown_timed_out": True}),
    ):
        cls_bad, bad_errs = modal_sim_app.classify_phase23_result(bad, allow_forced_exit=True)
        assert cls_bad == "BLOCKED" and len(bad_errs) >= 1


def test_real_isolated_subprocess_forced_exit_preserves_report_and_parent_survives() -> None:
    report = _make_forced_exit_report()
    child_code = (
        "import json, os, sys; "
        "print('[INFO][AppLauncher]: banner', flush=True); "
        "print('[HOROS_STAGE] ' + json.dumps({'stage': 'shutdown_done'}), file=sys.stderr, flush=True); "
        f"print({json.dumps(json.dumps(report, indent=2))}, flush=True); "
        "sys.stdout.flush(); sys.stderr.flush(); os._exit(0)"
    )
    res = modal_sim_app._run_phase23_subprocess_streaming(
        cmd=[sys.executable, "-c", child_code],
        run_cwd=None,
        sub_env={},
        subprocess_timeout=10.0,
    )
    assert res["timed_out"] is False
    assert res["returncode"] == 0
    assert res["last_stage"] == "shutdown_done"
    extracted = modal_sim_app.extract_inline_qualification_report(res["stdout"])
    assert extracted == report
    cls, errs = modal_sim_app.classify_phase23_result(extracted, allow_forced_exit=True)
    assert cls == "PHYSICS_QUALIFIED_WITH_FORCED_EXIT" and errs == []
