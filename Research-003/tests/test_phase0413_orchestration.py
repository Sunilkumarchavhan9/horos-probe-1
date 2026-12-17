"""Offline tests for Phase 0.4.13 single controlled Stage A-C Brev orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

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
    write_detached_sha256_manifest,
)
from probe1_3d.phase0410_budget_guard import StageACBudgetConfig  # noqa: E402


class _FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class _FakeProc:
    def __init__(self, rc: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = rc
        self._stdout = stdout
        self._stderr = stderr
        self.pid = 99999

    def poll(self):
        return self.returncode

    def communicate(self, timeout=None):
        return self._stdout, self._stderr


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


def test_orchestrate_brev_stage_ac_full_lifecycle_and_cleanup(tmp_path: Path) -> None:
    clock = _FakeClock()
    executed_cmds: list[str] = []
    cleanup_cmds: list[str] = []

    def _popen(cmd, **_kwargs):
        cmd_str = " ".join(cmd)
        executed_cmds.append(cmd_str)
        clock.advance(30.0)
        if "verify_instance_and_ssh" in cmd_str or "echo SSH_READY" in cmd_str:
            return _FakeProc(0, "SSH_READY\n", "")
        if "brev copy" in cmd_str:
            rep_dir = tmp_path / "smoke_test_reports"
            rep_dir.mkdir(parents=True, exist_ok=True)
            rep = rep_dir / "phase03g_qualification_report.json"
            man = rep_dir / "phase03g_qualification_report.manifest.json"
            checks = {k: {"status": "PASS"} for k in PHYSICS_ONLY_REQUIRED_CHECKS}
            for k in PHYSICS_ONLY_PERMITTED_SKIPPED_CHECKS:
                checks[k] = {"status": "NOT_VERIFIED"}
            rep.write_text(
                json.dumps(
                    {
                        "phase": "0.3G",
                        "job_id": "phys-test",
                        "execution_mode": "physics_only",
                        "physics_only_status": "PASS",
                        "overall_status": "NOT_VERIFIED",
                        "generated_at_utc": "2099-01-01T00:00:00+00:00",
                        "checks": checks,
                    }
                ),
                encoding="utf-8",
            )
            write_detached_sha256_manifest(rep, man)
            return _FakeProc(0, "copied", "")
        return _FakeProc(0, "OK", "")

    def _run_fn(cmd):
        cleanup_cmds.append(" ".join(cmd))
        if "delete" in " ".join(cmd):
            return subprocess.CompletedProcess(cmd, 0, "deleted", "")
        return subprocess.CompletedProcess(cmd, 0, "No instances", "")

    res = brev_runner.orchestrate_brev_stage_ac(
        config=StageACBudgetConfig(hourly_rate_usd=2.69),
        gate=_valid_gate(),
        instance_name="horos-test-inst",
        job_id="phys-test",
        local_artifact_dir=tmp_path,
        eula_accepted_at="2026-12-15T06:54:32Z",
        eula_source="founder_explicit_confirmation",
        approver="Test Approver",
        use_wsl=False,
        popen_factory=_popen,
        run_fn=_run_fn,
        clock_fn=clock,
    )
    assert res["overall_status"] == "PHYSICS_ONLY_COMPLETE"
    assert res["cleanup"]["deleted_verified"] is True
    assert any("brev create horos-test-inst" in c for c in executed_cmds)
    assert any("run_phase03g_qualification.py --supervised --physics-only" in c for c in executed_cmds)
    assert any("delete horos-test-inst" in c for c in cleanup_cmds)


def test_orchestrate_stops_on_docker_build_failure_and_cleans_up(tmp_path: Path) -> None:
    clock = _FakeClock()
    executed_cmds: list[str] = []
    cleanup_cmds: list[str] = []

    def _popen(cmd, **_kwargs):
        cmd_str = " ".join(cmd)
        executed_cmds.append(cmd_str)
        clock.advance(20.0)
        if "echo SSH_READY" in cmd_str:
            return _FakeProc(0, "SSH_READY\n", "")
        if "docker build" in cmd_str:
            return _FakeProc(1, "", "build error")
        return _FakeProc(0, "OK", "")

    def _run_fn(cmd):
        cleanup_cmds.append(" ".join(cmd))
        return subprocess.CompletedProcess(cmd, 0, "No instances", "")

    res = brev_runner.orchestrate_brev_stage_ac(
        config=StageACBudgetConfig(hourly_rate_usd=2.69),
        gate=_valid_gate(),
        instance_name="horos-fail-inst",
        job_id="phys-fail",
        local_artifact_dir=tmp_path,
        eula_accepted_at="2026-12-15T06:54:32Z",
        eula_source="founder_explicit_confirmation",
        approver="Test Approver",
        use_wsl=False,
        popen_factory=_popen,
        run_fn=_run_fn,
        clock_fn=clock,
    )
    assert res["overall_status"] == "FAIL"
    assert "Docker build failed" in (res["reason"] or "")
    assert not any("run_phase03g_qualification.py" in c for c in executed_cmds)
    assert res["cleanup"]["deleted_verified"] is True
    assert any("delete horos-fail-inst" in c for c in cleanup_cmds)
