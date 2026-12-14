"""Automated tests for Phase 0.3E runtime qualification stages and acceptance criteria."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from probe1_3d.runtime_qualification import (
    STAGE_ORDER,
    StageResult,
    evaluate_contact_interaction_evidence,
    evaluate_qualification_acceptance,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_qualification_script():
    path = REPO_ROOT / "Research-003" / "scripts" / "run_phase03e_qualification.py"
    spec = importlib.util.spec_from_file_location("run_phase03e_qualification", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stage_result_validation_and_acceptance_fail_closed() -> None:
    with pytest.raises(ValueError, match="Unknown qualification stage"):
        StageResult(stage="unknown_stage", status="PASS")
    with pytest.raises(ValueError, match="Invalid stage status"):
        StageResult(stage="static_configuration_validation", status="MAYBE")

    # Missing stages -> NOT_VERIFIED, acceptance_criteria_met=False
    partial = {"static_configuration_validation": StageResult(stage="static_configuration_validation", status="PASS")}
    rep_partial = evaluate_qualification_acceptance(partial)
    assert rep_partial.overall_status == "NOT_VERIFIED"
    assert rep_partial.acceptance_criteria_met is False
    assert len(rep_partial.blocking_reasons) == 5

    # One FAIL -> QUALIFICATION_FAILED
    with_fail = {
        s: StageResult(stage=s, status="FAIL" if s == "camera_rendering_validation" else "PASS", reason="no vulkan")
        for s in STAGE_ORDER
    }
    rep_fail = evaluate_qualification_acceptance(with_fail)
    assert rep_fail.overall_status == "QUALIFICATION_FAILED"
    assert rep_fail.acceptance_criteria_met is False

    # All 6 PASS -> QUALIFICATION_PASSED
    all_pass = {s: StageResult(stage=s, status="PASS") for s in STAGE_ORDER}
    rep_ok = evaluate_qualification_acceptance(all_pass)
    assert rep_ok.overall_status == "QUALIFICATION_PASSED"
    assert rep_ok.acceptance_criteria_met is True
    assert rep_ok.blocking_reasons == ()


def test_contact_interaction_evidence_rejects_zero_and_missing_forces() -> None:
    assert evaluate_contact_interaction_evidence(net_forces_w=None).status == "NOT_VERIFIED"

    zero_res = evaluate_contact_interaction_evidence(net_forces_w=np.zeros((1, 3), dtype=np.float32))
    assert zero_res.status == "FAIL"
    assert "No physical contact interaction" in (zero_res.reason or "")

    nan_res = evaluate_contact_interaction_evidence(
        net_forces_w=np.array([[np.nan, 0.0, 2.0]], dtype=np.float32)
    )
    assert nan_res.status == "FAIL"

    bad_fm = evaluate_contact_interaction_evidence(
        net_forces_w=np.array([[0.0, 0.0, 2.5]], dtype=np.float32),
        force_matrix_w=np.full((1, 1, 4, 3), np.nan, dtype=np.float32),
    )
    assert bad_fm.status == "FAIL"

    ok_res = evaluate_contact_interaction_evidence(
        net_forces_w=np.array([[0.0, 0.0, 3.2]], dtype=np.float32),
        force_matrix_w=np.array([[[[0.0, 0.0, 3.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]], dtype=np.float32),
    )
    assert ok_res.status == "PASS"
    assert ok_res.details["max_net_force_n"] == pytest.approx(3.2)


def test_qualification_entrypoint_dry_run_and_fail_closed_execute(tmp_path: Path) -> None:
    mod = _load_qualification_script()

    dry_dir = tmp_path / "dry"
    rc_dry = mod.main(["--isaaclab-repo", str(tmp_path / "missing_isaaclab"), "--output-dir", str(dry_dir)])
    assert rc_dry == 0
    rep_dry = json.loads((dry_dir / "phase03e_qualification_report.json").read_text(encoding="utf-8"))
    assert rep_dry["overall_status"] == "NOT_VERIFIED"
    assert rep_dry["acceptance_criteria_met"] is False
    assert rep_dry["stages"]["static_configuration_validation"]["status"] == "PASS"
    assert rep_dry["stages"]["runtime_initialization_validation"]["status"] == "NOT_VERIFIED"
    assert rep_dry["task_trajectories_recorded"] == 0

    exec_dir = tmp_path / "exec_blocked"
    rc_exec = mod.main(
        ["--isaaclab-repo", str(tmp_path / "missing_isaaclab"), "--output-dir", str(exec_dir), "--execute"]
    )
    assert rc_exec == 1
    rep_exec = json.loads((exec_dir / "phase03e_qualification_report.json").read_text(encoding="utf-8"))
    assert rep_exec["overall_status"] == "NOT_VERIFIED"
    assert rep_exec["acceptance_criteria_met"] is False
