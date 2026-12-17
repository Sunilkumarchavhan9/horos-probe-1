"""Offline regression tests for Phase 0.4.14 qualification evidence & failure-safety hardening."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_brev_r580_physics_only as brev_runner  # noqa: E402
from probe1_3d.modal_sim_infra import HumanApprovalGate, NvidiaEulaAcceptanceRecord  # noqa: E402
from probe1_3d.phase03g_qualification import (  # noqa: E402
    PHYSICS_ONLY_PERMITTED_SKIPPED_CHECKS,
    PHYSICS_ONLY_REQUIRED_CHECKS,
    validate_physics_only_qualification_report,
    write_detached_sha256_manifest,
)
from probe1_3d.phase0410_budget_guard import (  # noqa: E402
    CleanupOutcome,
    StageACBudgetConfig,
    cleanup_brev_instance_idempotent,
    execute_stage_ac_with_guards,
)


def _valid_report_dict(**overrides) -> dict:
    checks = {k: {"status": "PASS"} for k in PHYSICS_ONLY_REQUIRED_CHECKS}
    for k in PHYSICS_ONLY_PERMITTED_SKIPPED_CHECKS:
        checks[k] = {"status": "NOT_VERIFIED"}
    base = {
        "phase": "0.3G",
        "job_id": "phase03g-r580-phys-01",
        "execution_mode": "physics_only",
        "physics_only_status": "PASS",
        "overall_status": "NOT_VERIFIED",
        "reason": None,
        "shutdown_error": None,
        "generated_at_utc": "2026-12-17T10:00:00+00:00",
        "checks": checks,
    }
    base.update(overrides)
    return base


def _write_with_manifest(tmp_path: Path, payload: dict) -> tuple[Path, Path]:
    rep = tmp_path / "phase03g_qualification_report.json"
    man = tmp_path / "phase03g_qualification_report.manifest.json"
    rep.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_detached_sha256_manifest(rep, man)
    return rep, man


def _valid_gate() -> HumanApprovalGate:
    eula = NvidiaEulaAcceptanceRecord(
        accepted=True,
        approver_identity="Test Approver",
        accepted_at_utc="2026-12-15T06:54:32Z",
        acceptance_source="founder_explicit_confirmation",
    )
    return HumanApprovalGate(
        nvidia_eula_accepted=True,
        approve_remote_image_build=True,
        approve_gpu_provisioning=True,
        approve_paid_job_execution=True,
        approve_remote_artifact_write=True,
        approver_identity="Test Approver",
        eula_record=eula,
    )


class _FakeProc:
    def __init__(self, rc: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = rc
        self._stdout = stdout
        self._stderr = stderr
        self.pid = 77777

    def poll(self):
        return self.returncode

    def communicate(self, timeout=None):
        return self._stdout, self._stderr


def test_valid_physics_only_report_passes_with_skipped_04_and_10(tmp_path: Path) -> None:
    rep, man = _write_with_manifest(tmp_path, _valid_report_dict())
    ok, msg, parsed = validate_physics_only_qualification_report(
        rep, man, expected_job_id="phase03g-r580-phys-01", expected_started_after_utc="2026-12-17T09:00:00+00:00"
    )
    assert ok is True
    assert msg == "PHYSICS_ONLY_REPORT_VERIFIED"
    assert parsed["physics_only_status"] == "PASS"
    assert parsed["overall_status"] == "NOT_VERIFIED"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["checks"]["08_physics_stepping"].update({"status": "FAIL"}),
        lambda d: d["checks"]["09_gravity_and_contact_measurable"].update({"status": "NOT_VERIFIED"}),
        lambda d: d["checks"].pop("07_franka_scene_initialization"),
        lambda d: d["checks"].update({"12_extra_skipped": {"status": "SKIPPED"}}),
        lambda d: d.update({"job_id": "wrong-job-id"}),
        lambda d: d.update({"execution_mode": "full_eleven_point"}),
        lambda d: d.update({"generated_at_utc": "2026-12-17T08:00:00+00:00"}),
        lambda d: d.update({"reason": "Simulation crash occurred", "overall_status": "FAIL"}),
    ],
)
def test_invalid_physics_only_reports_fail_closed(tmp_path: Path, mutator) -> None:
    payload = _valid_report_dict()
    mutator(payload)
    rep, man = _write_with_manifest(tmp_path, payload)
    ok, _, _ = validate_physics_only_qualification_report(
        rep, man, expected_job_id="phase03g-r580-phys-01", expected_started_after_utc="2026-12-17T09:00:00+00:00"
    )
    assert ok is False


def test_invalid_json_and_manifest_mismatch_rejected(tmp_path: Path) -> None:
    rep = tmp_path / "phase03g_qualification_report.json"
    man = tmp_path / "phase03g_qualification_report.manifest.json"
    rep.write_text("{bad json", encoding="utf-8")
    write_detached_sha256_manifest(rep, man)
    ok_json, _, _ = validate_physics_only_qualification_report(rep, man, expected_job_id="phase03g-r580-phys-01")
    assert ok_json is False

    rep2, man2 = _write_with_manifest(tmp_path / "sub" if False else tmp_path, _valid_report_dict())
    rep2.write_text(json.dumps(_valid_report_dict(job_id="tampered")), encoding="utf-8")
    ok_sha, msg_sha, _ = validate_physics_only_qualification_report(rep2, man2, expected_job_id="phase03g-r580-phys-01")
    assert ok_sha is False
    assert "manifest" in msg_sha.lower()


def test_partial_provisioning_timeout_runs_cleanup_and_preexisting_not_deleted(tmp_path: Path) -> None:
    cleanup_calls: list[str] = []

    def _popen_timeout(cmd, **_kwargs):
        if "brev create" in " ".join(cmd):
            raise subprocess.TimeoutExpired(cmd, 600)
        return _FakeProc(0, "OK", "")

    def _run_ok(cmd):
        cmd_s = " ".join(cmd)
        if "delete" in cmd_s:
            cleanup_calls.append(cmd_s)
            return subprocess.CompletedProcess(cmd, 0, "deleted", "")
        return subprocess.CompletedProcess(cmd, 0, "No instances", "")

    res = brev_runner.orchestrate_brev_stage_ac(
        config=StageACBudgetConfig(hourly_rate_usd=2.69),
        gate=_valid_gate(),
        instance_name="horos-partial-inst",
        job_id="phys-partial",
        local_artifact_dir=tmp_path,
        eula_accepted_at="2026-12-15T06:54:32Z",
        eula_source="founder_explicit_confirmation",
        approver="Test Approver",
        use_wsl=False,
        popen_factory=_popen_timeout,
        run_fn=_run_ok,
    )
    assert res["overall_status"] == "FAIL"
    assert res["provisioning_attempted"] is True
    assert res["cleanup"]["deleted_verified"] is True
    assert any("delete horos-partial-inst" in c for c in cleanup_calls)

    # Pre-existing instance with same name must block WITHOUT deleting it
    del_pre: list[str] = []

    def _run_preexisting(cmd):
        cmd_s = " ".join(cmd)
        if "delete" in cmd_s:
            del_pre.append(cmd_s)
        return subprocess.CompletedProcess(cmd, 0, " horos-preexisting RUNNING ", "")

    res_pre = brev_runner.orchestrate_brev_stage_ac(
        config=StageACBudgetConfig(hourly_rate_usd=2.69),
        gate=_valid_gate(),
        instance_name="horos-preexisting",
        job_id="phys-pre",
        local_artifact_dir=tmp_path,
        eula_accepted_at="2026-12-15T06:54:32Z",
        eula_source="founder_explicit_confirmation",
        approver="Test Approver",
        use_wsl=False,
        popen_factory=lambda *a, **kw: _FakeProc(0, "OK", ""),
        run_fn=_run_preexisting,
    )
    assert res_pre["overall_status"] == "FAIL"
    assert "PreexistingInstanceError" in (res_pre["reason"] or "")
    assert del_pre == []


@pytest.mark.parametrize(
    "fail_token",
    ["echo SSH_READY", "nvidia-smi", "brev refresh", "docker build", "vulkaninfo", "run_phase03g_qualification.py", "brev copy"],
)
def test_every_stage_failure_triggers_cleanup_and_fails(tmp_path: Path, fail_token: str) -> None:
    def _popen(cmd, **_kwargs):
        cmd_s = " ".join(cmd)
        if fail_token in cmd_s:
            return _FakeProc(1, "", f"failed at {fail_token}")
        if "echo SSH_READY" in cmd_s:
            return _FakeProc(0, "SSH_READY\n", "")
        return _FakeProc(0, "OK", "")

    res = brev_runner.orchestrate_brev_stage_ac(
        config=StageACBudgetConfig(hourly_rate_usd=2.69),
        gate=_valid_gate(),
        instance_name="horos-stage-fail",
        job_id="phys-fail",
        local_artifact_dir=tmp_path,
        eula_accepted_at="2026-12-15T06:54:32Z",
        eula_source="founder_explicit_confirmation",
        approver="Test Approver",
        use_wsl=False,
        popen_factory=_popen,
        run_fn=lambda cmd: subprocess.CompletedProcess(cmd, 0, "No instances", ""),
    )
    assert res["overall_status"] == "FAIL"
    assert res["cleanup"]["deleted_verified"] is True


def test_cleanup_failure_and_still_present_in_inventory_surfaces_failure() -> None:
    out = cleanup_brev_instance_idempotent(
        "horos-stuck",
        instance_id="horos-stuck",
        run_fn=lambda cmd: subprocess.CompletedProcess(cmd, 0, "horos-stuck RUNNING" if "ls" in cmd else "ok", ""),
    )
    assert out.deleted_verified is False
    assert out.status == "DELETE_FAILED"

    res = execute_stage_ac_with_guards(
        config=StageACBudgetConfig(hourly_rate_usd=2.69),
        authorized=True,
        eula_accepted=True,
        provision_fn=lambda g: {"instance_name": "horos-stuck", "instance_id": "horos-stuck"},
        stage_steps=[],
        cleanup_fn=lambda *a: (_ for _ in ()).throw(RuntimeError("cleanup crash")),
    )
    assert res["overall_status"] == "FAIL_CLEANUP_INCOMPLETE"
    assert res["cleanup"]["deleted_verified"] is False
