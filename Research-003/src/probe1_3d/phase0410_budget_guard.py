"""HOROS PROBE-1 — Phase 0.4.10 Budget Enforcement, Wall-Clock & Cleanup Guard.

Single source of truth for the proposed Stage A-C R580 physics-only limits
($5.00 USD hard ceiling, 75-minute wall-clock deadline starting BEFORE
provisioning), conservative runtime-based spend estimation, fail-closed
subprocess-tree timeout propagation, and idempotent instance cleanup.

NOTE: Estimated costs are conservative local runtime estimates and are NEVER
confirmed provider billing. This module defaults to non-executable dry-run and
never provisions GPUs without explicit founder authorization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
import os
import signal
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Sequence


PROPOSED_MAX_SPEND_USD: float = 5.00
PROPOSED_MAX_WALL_CLOCK_MINUTES: int = 75
PROPOSED_MAX_WALL_CLOCK_SECONDS: int = PROPOSED_MAX_WALL_CLOCK_MINUTES * 60  # 4500s
DEFAULT_SAFETY_MARGIN_USD: float = 0.25
TARGET_INSTANCE_TYPE: str = "g6e.2xlarge"
TARGET_PROVIDER: str = "aws"
TARGET_GPU_NAME: str = "NVIDIA L40S"
TARGET_GPU_VRAM_GB: int = 48
TARGET_MIN_DISK_GB: int = 150
TARGET_DRIVER_RANGE: str = "580.65.06 <= version < 581.0.0"
QUALIFICATION_MODE: str = "physics_only"
AUTHORIZATION_STATUS: str = "PENDING_FOUNDER_AUTHORIZATION"


class BudgetExceededError(RuntimeError):
    """Raised when estimated spend reaches or would exceed the hard spending ceiling."""


class WallClockDeadlineExceeded(TimeoutError):
    """Raised when the end-to-end Stage A-C wall-clock deadline expires."""


class ExecutionBlockedError(PermissionError):
    """Raised when founder authorization, pricing, or instance identity fails closed."""


class PreexistingInstanceError(ExecutionBlockedError):
    """Raised when the planned instance name already exists before provisioning."""


@dataclass(frozen=True)
class StageACBudgetConfig:
    """Single source of truth for proposed Stage A-C R580 physics-only limits."""

    max_spend_usd: float = PROPOSED_MAX_SPEND_USD
    max_wall_clock_seconds: int = PROPOSED_MAX_WALL_CLOCK_SECONDS
    safety_margin_usd: float = DEFAULT_SAFETY_MARGIN_USD
    target_instance_type: str = TARGET_INSTANCE_TYPE
    target_provider: str = TARGET_PROVIDER
    target_gpu_name: str = TARGET_GPU_NAME
    target_gpu_vram_gb: int = TARGET_GPU_VRAM_GB
    min_disk_gb: int = TARGET_MIN_DISK_GB
    target_driver_range: str = TARGET_DRIVER_RANGE
    qualification_mode: str = QUALIFICATION_MODE
    operation_a_excluded: bool = True
    authorization_status: str = AUTHORIZATION_STATUS
    hourly_rate_usd: Optional[float] = None
    disk_rate_per_gb_month_usd: float = 0.12

    def validate_pricing(self) -> float:
        """Fail closed if hourly pricing is missing, non-finite, or <= 0."""
        if self.max_spend_usd <= 0 or not math.isfinite(self.max_spend_usd):
            raise ExecutionBlockedError(f"Invalid max_spend_usd: {self.max_spend_usd!r}")
        if self.max_wall_clock_seconds <= 0:
            raise ExecutionBlockedError(f"Invalid max_wall_clock_seconds: {self.max_wall_clock_seconds!r}")
        if self.safety_margin_usd < 0 or not math.isfinite(self.safety_margin_usd):
            raise ExecutionBlockedError(f"Invalid safety_margin_usd: {self.safety_margin_usd!r}")
        if (
            self.hourly_rate_usd is None
            or not isinstance(self.hourly_rate_usd, (int, float))
            or not math.isfinite(self.hourly_rate_usd)
            or self.hourly_rate_usd <= 0.0
        ):
            raise ExecutionBlockedError(
                "Missing or invalid provider hourly_rate_usd; cannot enforce $5.00 spend ceiling."
            )
        if (
            not isinstance(self.disk_rate_per_gb_month_usd, (int, float))
            or not math.isfinite(self.disk_rate_per_gb_month_usd)
            or self.disk_rate_per_gb_month_usd < 0.0
        ):
            raise ExecutionBlockedError(f"Invalid disk_rate_per_gb_month_usd: {self.disk_rate_per_gb_month_usd!r}")
        return float(self.hourly_rate_usd)


class StageACBudgetAndDeadlineGuard:
    """Enforces end-to-end wall-clock deadline and conservative spend ceiling."""

    def __init__(
        self,
        config: StageACBudgetConfig,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        utc_now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.config = config
        self._clock = clock_fn
        self._utc_now = utc_now_fn
        self._started_monotonic: Optional[float] = None
        self._started_utc: Optional[str] = None
        self._deadline_monotonic: Optional[float] = None
        self._hourly_rate: Optional[float] = None

    @property
    def started(self) -> bool:
        return self._started_monotonic is not None

    @property
    def started_utc(self) -> Optional[str]:
        return self._started_utc

    def start_before_provisioning(self) -> None:
        """Start the 75-minute wall-clock deadline BEFORE instance provisioning."""
        if self._started_monotonic is not None:
            return
        self._hourly_rate = self.config.validate_pricing()
        now = float(self._clock())
        if not math.isfinite(now):
            raise ExecutionBlockedError("Clock returned non-finite timestamp.")
        self._started_monotonic = now
        self._started_utc = self._utc_now().isoformat()
        self._deadline_monotonic = now + float(self.config.max_wall_clock_seconds)

    def elapsed_seconds(self) -> float:
        if self._started_monotonic is None:
            return 0.0
        now = float(self._clock())
        if not math.isfinite(now) or now < self._started_monotonic:
            raise ExecutionBlockedError("Elapsed time is negative or non-finite; failing closed.")
        return now - self._started_monotonic

    def remaining_seconds(self) -> float:
        if self._deadline_monotonic is None:
            raise ExecutionBlockedError("Deadline guard has not been started before provisioning.")
        return max(0.0, self._deadline_monotonic - float(self._clock()))

    def estimated_accrued_cost_usd(self) -> float:
        if self._hourly_rate is None:
            self._hourly_rate = self.config.validate_pricing()
        elapsed_hrs = self.elapsed_seconds() / 3600.0
        disk_hourly = (self.config.min_disk_gb * self.config.disk_rate_per_gb_month_usd) / (30.0 * 24.0)
        return round(elapsed_hrs * (self._hourly_rate + disk_hourly), 6)

    def estimated_remaining_budget_usd(self) -> float:
        return round(self.config.max_spend_usd - self.estimated_accrued_cost_usd(), 6)

    def estimate_step_cost_usd(self, estimated_duration_seconds: float) -> float:
        if self._hourly_rate is None:
            self._hourly_rate = self.config.validate_pricing()
        disk_hourly = (self.config.min_disk_gb * self.config.disk_rate_per_gb_month_usd) / (30.0 * 24.0)
        return round((max(0.0, estimated_duration_seconds) / 3600.0) * (self._hourly_rate + disk_hourly), 6)

    def check_limits(
        self,
        step_name: str,
        *,
        min_required_seconds: float = 0.0,
        estimated_step_duration_seconds: float = 0.0,
    ) -> float:
        """Fail closed if deadline expired, spend reached, or remaining margin is insufficient."""
        if not self.started:
            raise ExecutionBlockedError(f"Cannot start {step_name!r}: wall-clock deadline not started.")
        rem_sec = self.remaining_seconds()
        if rem_sec <= 0.0 or rem_sec < min_required_seconds:
            raise WallClockDeadlineExceeded(
                f"Wall-clock deadline exhausted before/during {step_name!r}: "
                f"remaining={rem_sec:.1f}s < required={min_required_seconds:.1f}s."
            )
        accrued = self.estimated_accrued_cost_usd()
        rem_usd = self.estimated_remaining_budget_usd()
        if accrued >= self.config.max_spend_usd:
            raise BudgetExceededError(
                f"Estimated spend ${accrued:.4f} reached hard ceiling ${self.config.max_spend_usd:.2f} "
                f"at step {step_name!r}."
            )
        est_step_cost = self.estimate_step_cost_usd(estimated_step_duration_seconds)
        usable_rem = rem_usd - self.config.safety_margin_usd
        if est_step_cost > usable_rem:
            raise BudgetExceededError(
                f"Insufficient remaining budget for {step_name!r}: est_step=${est_step_cost:.4f} > "
                f"usable_remaining=${usable_rem:.4f} (accrued=${accrued:.4f}, margin=${self.config.safety_margin_usd:.2f})."
            )
        return rem_sec

    def summary(self) -> Dict[str, Any]:
        return {
            "started_at_utc": self._started_utc,
            "elapsed_seconds": round(self.elapsed_seconds(), 2),
            "remaining_seconds": round(self.remaining_seconds(), 2) if self.started else self.config.max_wall_clock_seconds,
            "max_wall_clock_seconds": self.config.max_wall_clock_seconds,
            "max_spend_usd": self.config.max_spend_usd,
            "safety_margin_usd": self.config.safety_margin_usd,
            "estimated_accrued_cost_usd": self.estimated_accrued_cost_usd() if self._hourly_rate else 0.0,
            "estimated_remaining_budget_usd": (
                self.estimated_remaining_budget_usd() if self._hourly_rate else self.config.max_spend_usd
            ),
            "billing_disclaimer": "Estimated runtime-based cost only; NOT confirmed provider billing.",
        }


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate/kill subprocess and any children without leaving orphans."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except Exception:
            proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def run_command_with_deadline(
    cmd: Sequence[str],
    guard: StageACBudgetAndDeadlineGuard,
    *,
    step_name: str,
    step_timeout_seconds: Optional[float] = None,
    min_required_seconds: float = 1.0,
    estimated_step_duration_seconds: float = 0.0,
    popen_factory: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess bounded by the remaining Stage A-C wall-clock deadline."""
    rem_sec = guard.check_limits(
        step_name,
        min_required_seconds=min_required_seconds,
        estimated_step_duration_seconds=estimated_step_duration_seconds,
    )
    effective_timeout = rem_sec if step_timeout_seconds is None else min(rem_sec, float(step_timeout_seconds))
    popen_kwargs: Dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    proc = popen_factory(list(cmd), **popen_kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=effective_timeout)
    except subprocess.TimeoutExpired as exc:
        _kill_process_tree(proc)
        raise WallClockDeadlineExceeded(
            f"Subprocess {step_name!r} exceeded effective timeout {effective_timeout:.1f}s: {exc}"
        ) from exc
    except BaseException:
        _kill_process_tree(proc)
        raise
    return subprocess.CompletedProcess(list(cmd), proc.returncode, stdout, stderr)


@dataclass
class CleanupOutcome:
    attempted: bool = False
    instance_name: Optional[str] = None
    instance_id: Optional[str] = None
    deleted_verified: bool = False
    already_cleaned: bool = False
    status: str = "NOT_ATTEMPTED"
    error: Optional[str] = None
    attempts: int = 0


def cleanup_brev_instance_idempotent(
    instance_name: Optional[str],
    *,
    instance_id: Optional[str] = None,
    prior_outcome: Optional[CleanupOutcome] = None,
    run_fn: Callable[[Sequence[str]], subprocess.CompletedProcess[str]] = lambda c: subprocess.run(
        list(c), capture_output=True, text=True, timeout=30, check=False
    ),
    brev_bin: str = "brev",
) -> CleanupOutcome:
    """Idempotently delete a Brev instance and verify removal via `brev ls`."""
    if prior_outcome is not None and prior_outcome.deleted_verified:
        return CleanupOutcome(
            attempted=prior_outcome.attempted,
            instance_name=prior_outcome.instance_name,
            instance_id=prior_outcome.instance_id,
            deleted_verified=True,
            already_cleaned=True,
            status="ALREADY_CLEANED",
            attempts=prior_outcome.attempts,
        )
    if not instance_name or not instance_name.strip():
        return CleanupOutcome(
            attempted=False,
            instance_name=instance_name,
            instance_id=instance_id,
            deleted_verified=False,
            status="FAILED_MISSING_INSTANCE_IDENTITY",
            error="Instance name missing; cannot verify or delete cloud instance.",
        )

    attempts = (prior_outcome.attempts if prior_outcome else 0) + 1
    del_res = run_fn([brev_bin, "delete", instance_name])
    ls_res = run_fn([brev_bin, "ls"])
    ls_out = (ls_res.stdout or "") + "\n" + (ls_res.stderr or "")
    still_running = False
    for line in ls_out.splitlines():
        if instance_name in line and "DELETING" not in line.upper():
            still_running = True
            break

    if del_res.returncode == 0 and ls_res.returncode == 0 and not still_running:
        return CleanupOutcome(
            attempted=True,
            instance_name=instance_name,
            instance_id=instance_id,
            deleted_verified=True,
            status="DELETED_VERIFIED",
            attempts=attempts,
        )

    err_msg = f"delete_rc={del_res.returncode}, ls_rc={ls_res.returncode}, still_running={still_running}"
    if del_res.stderr:
        err_msg += f", stderr={del_res.stderr.strip()}"
    return CleanupOutcome(
        attempted=True,
        instance_name=instance_name,
        instance_id=instance_id,
        deleted_verified=False,
        status="DELETE_FAILED",
        error=err_msg,
        attempts=attempts,
    )


def execute_stage_ac_with_guards(
    *,
    config: StageACBudgetConfig,
    authorized: bool,
    eula_accepted: bool,
    provision_fn: Callable[[StageACBudgetAndDeadlineGuard], Dict[str, Any]],
    stage_steps: Sequence[tuple[str, float, float, Callable[[StageACBudgetAndDeadlineGuard, str], Dict[str, Any]]]],
    cleanup_fn: Callable[[Optional[str], Optional[str], Optional[CleanupOutcome]], CleanupOutcome],
    planned_instance_name: Optional[str] = None,
    clock_fn: Callable[[], float] = time.monotonic,
    utc_now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> Dict[str, Any]:
    """Execute Stage A-C workflow with pre-provisioning deadline, spend cap, and guaranteed cleanup."""
    if not authorized or not eula_accepted:
        return {
            "overall_status": "BLOCKED_BY_APPROVAL",
            "authorization_status": AUTHORIZATION_STATUS,
            "gpu_provisioned": False,
            "cloud_spend_usd": 0.0,
            "reason": "Explicit founder authorization and NVIDIA EULA acceptance required before provisioning.",
            "budget_summary": StageACBudgetAndDeadlineGuard(config, clock_fn=clock_fn, utc_now_fn=utc_now_fn).summary(),
            "cleanup": asdict(CleanupOutcome(status="NOT_NEEDED_NO_INSTANCE")),
        }

    guard = StageACBudgetAndDeadlineGuard(config, clock_fn=clock_fn, utc_now_fn=utc_now_fn)
    guard.start_before_provisioning()

    instance_name: Optional[str] = None
    instance_id: Optional[str] = None
    provisioning_attempted = False
    preexisting_conflict = False
    cleanup_outcome: Optional[CleanupOutcome] = None
    step_results: Dict[str, Any] = {}
    failure_reason: Optional[str] = None
    overall_status = "FAIL"

    try:
        guard.check_limits("provision_and_boot", min_required_seconds=1.0, estimated_step_duration_seconds=480.0)
        provisioning_attempted = True
        prov = provision_fn(guard)
        instance_name = prov.get("instance_name")
        instance_id = prov.get("instance_id")
        if not instance_name or not str(instance_name).strip() or not instance_id or not str(instance_id).strip():
            raise ExecutionBlockedError(
                f"Unknown/incomplete instance identity returned by provisioning: name={instance_name!r}, id={instance_id!r}."
            )
        step_results["provision_and_boot"] = prov

        for step_name, min_sec, est_dur_sec, step_fn in stage_steps:
            guard.check_limits(
                step_name,
                min_required_seconds=min_sec,
                estimated_step_duration_seconds=est_dur_sec,
            )
            res = step_fn(guard, str(instance_name))
            step_results[step_name] = res
            if res.get("status") == "FAIL":
                failure_reason = res.get("reason") or f"Stage {step_name} failed."
                break
        else:
            guard.check_limits("post_stage_completion", min_required_seconds=0.0, estimated_step_duration_seconds=0.0)
            overall_status = "PHYSICS_ONLY_COMPLETE"
    except PreexistingInstanceError as exc:
        preexisting_conflict = True
        failure_reason = f"{type(exc).__name__}: {exc}"
        overall_status = "FAIL"
    except BaseException as exc:
        failure_reason = f"{type(exc).__name__}: {exc}"
        overall_status = "ABORTED_INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAIL"
    finally:
        target_name = instance_name or (planned_instance_name if provisioning_attempted and not preexisting_conflict else None)
        target_id = instance_id or target_name
        if target_name is not None or target_id is not None:
            try:
                cleanup_outcome = cleanup_fn(target_name, target_id, cleanup_outcome)
            except Exception as cleanup_exc:
                cleanup_outcome = CleanupOutcome(
                    attempted=True,
                    instance_name=target_name,
                    instance_id=target_id,
                    deleted_verified=False,
                    status="DELETE_FAILED",
                    error=f"Cleanup exception: {type(cleanup_exc).__name__}: {cleanup_exc}",
                    attempts=1,
                )
        else:
            cleanup_outcome = CleanupOutcome(status="NOT_NEEDED_NO_INSTANCE")

    if cleanup_outcome is not None and (cleanup_outcome.status == "DELETE_FAILED" or (cleanup_outcome.attempted and not cleanup_outcome.deleted_verified)):
        overall_status = "FAIL_CLEANUP_INCOMPLETE"
        failure_reason = (failure_reason or "") + f" | Cleanup failed: {cleanup_outcome.error}"

    return {
        "overall_status": overall_status,
        "authorization_status": AUTHORIZATION_STATUS,
        "qualification_mode": config.qualification_mode,
        "operation_a_excluded": config.operation_a_excluded,
        "provisioning_attempted": provisioning_attempted,
        "instance_name": instance_name,
        "instance_id": instance_id,
        "reason": failure_reason,
        "finished_at_utc": utc_now_fn().isoformat(),
        "step_results": step_results,
        "budget_summary": guard.summary(),
        "cleanup": asdict(cleanup_outcome),
    }
