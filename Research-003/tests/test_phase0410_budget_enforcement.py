"""Offline deterministic tests for Phase 0.4.10 budget, deadline, subprocess, and cleanup guards."""

from __future__ import annotations

from datetime import datetime, timezone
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
import run_phase03g_qualification as qual_runner  # noqa: E402
from probe1_3d.phase03g_qualification import write_detached_sha256_manifest  # noqa: E402
from probe1_3d.phase0410_budget_guard import (  # noqa: E402
    AUTHORIZATION_STATUS,
    CleanupOutcome,
    PROPOSED_MAX_SPEND_USD,
    PROPOSED_MAX_WALL_CLOCK_SECONDS,
    StageACBudgetAndDeadlineGuard,
    StageACBudgetConfig,
    cleanup_brev_instance_idempotent,
    execute_stage_ac_with_guards,
    run_command_with_deadline,
)


class _FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.t = initial

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _cfg(**overrides) -> StageACBudgetConfig:
    base = StageACBudgetConfig(hourly_rate_usd=2.69)
    for k, v in overrides.items():
        object.__setattr__(base, k, v)
    return base


def _ok_cleanup(name, iid, prior) -> CleanupOutcome:
    return CleanupOutcome(attempted=True, instance_name=name, instance_id=iid, deleted_verified=True, status="DELETED_VERIFIED", attempts=1)


def test_source_of_truth_defaults_75min_and_5usd() -> None:
    cfg = StageACBudgetConfig()
    assert cfg.max_spend_usd == 5.00 == PROPOSED_MAX_SPEND_USD
    assert cfg.max_wall_clock_seconds == 4500 == PROPOSED_MAX_WALL_CLOCK_SECONDS
    assert cfg.authorization_status == "PENDING_FOUNDER_AUTHORIZATION" == AUTHORIZATION_STATUS
    assert cfg.operation_a_excluded is True


def test_deadline_begins_before_provisioning() -> None:
    clock = _FakeClock(500.0)
    observed = {}

    def _prov(guard: StageACBudgetAndDeadlineGuard):
        observed["started_before_prov"] = guard.started
        clock.advance(120.0)
        return {"instance_name": "inst-1", "instance_id": "id-1"}

    res = execute_stage_ac_with_guards(
        config=StageACBudgetConfig(hourly_rate_usd=2.69),
        authorized=True,
        eula_accepted=True,
        provision_fn=_prov,
        stage_steps=[],
        cleanup_fn=_ok_cleanup,
        clock_fn=clock,
    )
    assert observed["started_before_prov"] is True
    assert res["budget_summary"]["elapsed_seconds"] == 120.0


@pytest.mark.parametrize("expire_stage", ["provision_and_boot", "driver_install_and_reboot", "docker_build", "physics_only"])
def test_deadline_expires_during_stages_triggers_cleanup(expire_stage: str) -> None:
    clock = _FakeClock(0.0)
    cleaned = {"called": False}

    def _prov(guard):
        if expire_stage == "provision_and_boot":
            clock.advance(4501.0)
        else:
            clock.advance(420.0)
        return {"instance_name": "inst-exp", "instance_id": "id-exp"}

    def _step(name):
        def _fn(guard, inst):
            if name == expire_stage:
                clock.advance(4200.0)
            else:
                clock.advance(60.0)
            return {"status": "PASS"}
        return _fn

    def _cleanup(name, iid, prior):
        cleaned["called"] = True
        return _ok_cleanup(name, iid, prior)

    steps = [
        ("driver_install_and_reboot", 10.0, 60.0, _step("driver_install_and_reboot")),
        ("docker_build", 10.0, 60.0, _step("docker_build")),
        ("physics_only", 10.0, 60.0, _step("physics_only")),
    ]
    res = execute_stage_ac_with_guards(
        config=StageACBudgetConfig(hourly_rate_usd=2.69),
        authorized=True,
        eula_accepted=True,
        provision_fn=_prov,
        stage_steps=steps,
        cleanup_fn=_cleanup,
        clock_fn=clock,
    )
    assert res["overall_status"] == "FAIL"
    assert "WallClockDeadlineExceeded" in (res["reason"] or "")
    assert cleaned["called"] is True
    assert res["cleanup"]["deleted_verified"] is True


def test_estimated_spend_reaches_5usd_hard_ceiling() -> None:
    clock = _FakeClock(0.0)
    guard = StageACBudgetAndDeadlineGuard(
        StageACBudgetConfig(hourly_rate_usd=5.00, max_wall_clock_seconds=10000),
        clock_fn=clock,
    )
    guard.start_before_provisioning()
    clock.advance(3600.0)
    with pytest.raises(Exception, match="reached hard ceiling"):
        guard.check_limits("physics_only")


def test_insufficient_remaining_budget_blocks_next_expensive_step() -> None:
    clock = _FakeClock(0.0)
    guard = StageACBudgetAndDeadlineGuard(
        StageACBudgetConfig(hourly_rate_usd=4.00, max_spend_usd=5.00, safety_margin_usd=0.25, max_wall_clock_seconds=10000),
        clock_fn=clock,
    )
    guard.start_before_provisioning()
    clock.advance(3600.0)  # ~$4.02 accrued -> ~$0.98 remaining, usable ~$0.73
    with pytest.raises(Exception, match="Insufficient remaining budget"):
        guard.check_limits("docker_build", estimated_step_duration_seconds=1800.0)  # ~$2.01 > $0.73


@pytest.mark.parametrize("bad_rate", [None, 0.0, -1.5, float("nan"), float("inf")])
def test_missing_or_invalid_pricing_fails_closed(bad_rate) -> None:
    cfg = StageACBudgetConfig(hourly_rate_usd=bad_rate)
    with pytest.raises(Exception, match="hourly_rate_usd"):
        cfg.validate_pricing()


def test_unknown_instance_identity_fails_closed() -> None:
    res = execute_stage_ac_with_guards(
        config=StageACBudgetConfig(hourly_rate_usd=2.69),
        authorized=True,
        eula_accepted=True,
        provision_fn=lambda g: {"instance_name": "", "instance_id": None},
        stage_steps=[],
        cleanup_fn=_ok_cleanup,
    )
    assert res["overall_status"] == "FAIL"
    assert "instance identity" in (res["reason"] or "").lower()


def test_child_process_timeout_terminates_process_tree() -> None:
    clock = _FakeClock(0.0)
    guard = StageACBudgetAndDeadlineGuard(StageACBudgetConfig(hourly_rate_usd=2.69), clock_fn=clock)
    guard.start_before_provisioning()
    with pytest.raises(TimeoutError, match="exceeded effective timeout"):
        run_command_with_deadline(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            guard,
            step_name="slow_child",
            step_timeout_seconds=0.2,
        )


def test_exception_and_interrupt_trigger_cleanup() -> None:
    cleaned = {"count": 0}

    def _cleanup(name, iid, prior):
        cleaned["count"] += 1
        return _ok_cleanup(name, iid, prior)

    res_exc = execute_stage_ac_with_guards(
        config=StageACBudgetConfig(hourly_rate_usd=2.69),
        authorized=True,
        eula_accepted=True,
        provision_fn=lambda g: {"instance_name": "inst-e", "instance_id": "id-e"},
        stage_steps=[("docker_build", 1.0, 10.0, lambda g, n: (_ for _ in ()).throw(RuntimeError("boom")))],
        cleanup_fn=_cleanup,
    )
    assert res_exc["overall_status"] == "FAIL"
    assert cleaned["count"] == 1

    res_int = execute_stage_ac_with_guards(
        config=StageACBudgetConfig(hourly_rate_usd=2.69),
        authorized=True,
        eula_accepted=True,
        provision_fn=lambda g: {"instance_name": "inst-i", "instance_id": "id-i"},
        stage_steps=[("docker_build", 1.0, 10.0, lambda g, n: (_ for _ in ()).throw(KeyboardInterrupt()))],
        cleanup_fn=_cleanup,
    )
    assert res_int["overall_status"] == "ABORTED_INTERRUPTED"
    assert cleaned["count"] == 2


def test_repeated_cleanup_idempotent_and_failed_deletion_reported() -> None:
    calls = {"del": 0}

    def _fake_run(cmd):
        if cmd[1] == "delete":
            calls["del"] += 1
            return subprocess.CompletedProcess(cmd, 0, "deleted", "")
        return subprocess.CompletedProcess(cmd, 0, "No instances", "")

    out1 = cleanup_brev_instance_idempotent("inst-1", instance_id="id-1", run_fn=_fake_run)
    assert out1.deleted_verified is True
    assert out1.status == "DELETED_VERIFIED"
    out2 = cleanup_brev_instance_idempotent("inst-1", instance_id="id-1", prior_outcome=out1, run_fn=_fake_run)
    assert out2.already_cleaned is True
    assert out2.status == "ALREADY_CLEANED"
    assert calls["del"] == 1

    def _fail_run(cmd):
        if cmd[1] == "delete":
            return subprocess.CompletedProcess(cmd, 1, "", "API error")
        return subprocess.CompletedProcess(cmd, 0, "inst-1 RUNNING", "")

    out_fail = cleanup_brev_instance_idempotent("inst-1", instance_id="id-1", run_fn=_fail_run)
    assert out_fail.deleted_verified is False
    assert out_fail.status == "DELETE_FAILED"
    assert "still_running=True" in (out_fail.error or "")


def test_authorization_and_75min_config_do_not_authorize_execution(capsys) -> None:
    rc = brev_runner.main(["--max-wall-clock-minutes", "75", "--max-spend-usd", "5.00"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "DRY_RUN_ONLY"
    assert payload["authorization_status"] == "PENDING_FOUNDER_AUTHORIZATION"
    assert payload["gpu_provisioned"] is False
    assert payload["cloud_spend_usd"] == 0.0

    res = execute_stage_ac_with_guards(
        config=StageACBudgetConfig(hourly_rate_usd=2.69, max_wall_clock_seconds=4500),
        authorized=False,
        eula_accepted=False,
        provision_fn=lambda g: pytest.fail("provision_fn must not be called without authorization"),
        stage_steps=[],
        cleanup_fn=_ok_cleanup,
    )
    assert res["overall_status"] == "BLOCKED_BY_APPROVAL"
    assert res["gpu_provisioned"] is False


def test_stage_d_blocked_and_tampered_physics_report_rejected(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        qual_runner,
        "evaluate_runtime_compatibility",
        lambda **_kw: {"status": "READY_FOR_SMOKE_TEST", "compatible": True, "blocking_reasons": []},
    )
    monkeypatch.setattr(qual_runner, "_collect_live_observations", lambda *a, **kw: pytest.fail("must not run live"))

    phys_rep = tmp_path / "phys.json"
    phys_man = tmp_path / "phys.manifest.json"
    phys_rep.write_text(
        json.dumps(
            {
                "overall_status": "NOT_VERIFIED",
                "checks": {
                    k: {"status": "PASS"}
                    for k in (
                        "01_modal_gpu_allocation_and_identity",
                        "02_nvidia_driver_and_cuda",
                        "03_vulkan_device_enumeration",
                        "05_isaac_sim_startup",
                        "06_isaac_lab_compatibility",
                        "07_franka_scene_initialization",
                        "08_physics_stepping",
                        "09_gravity_and_contact_measurable",
                    )
                },
            }
        ),
        encoding="utf-8",
    )
    write_detached_sha256_manifest(phys_rep, phys_man)

    # Without --approve-operation-a, Stage D is blocked
    out1 = tmp_path / "out1"
    out1.mkdir()
    rc1 = qual_runner.main(
        [
            "--output-dir", str(out1), "--execute", "--accept-nvidia-eula",
            "--approve-remote-image-build", "--approve-gpu-provisioning",
            "--approve-paid-job-execution", "--approve-remote-artifact-write",
            "--approver", "Test", "--eula-accepted-at", "2026-12-16T00:00:00Z",
            "--physics-only-report", str(phys_rep),
        ]
    )
    assert rc1 == 1
    assert "BLOCKED_BY_APPROVAL" in json.loads((out1 / "phase03g_qualification_report.json").read_text())["reason"]

    # Tamper with physics-only report -> rejected even with --approve-operation-a
    phys_rep.write_text('{"overall_status": "NOT_VERIFIED", "tampered": true}', encoding="utf-8")
    out2 = tmp_path / "out2"
    out2.mkdir()
    rc2 = qual_runner.main(
        [
            "--output-dir", str(out2), "--execute", "--accept-nvidia-eula",
            "--approve-remote-image-build", "--approve-gpu-provisioning",
            "--approve-paid-job-execution", "--approve-remote-artifact-write",
            "--approver", "Test", "--eula-accepted-at", "2026-12-16T00:00:00Z",
            "--physics-only-report", str(phys_rep), "--approve-operation-a",
        ]
    )
    assert rc2 == 1
    assert "manifest" in json.loads((out2 / "phase03g_qualification_report.json").read_text())["reason"].lower()
