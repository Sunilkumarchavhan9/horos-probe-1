#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.4.3 Live Trajectory Collection Runner.

Defaults to dry-run (`BLOCKED_BY_APPROVAL`). Live Isaac Sim 5.1.0 execution
requires explicit human approval flags and validated NVIDIA EULA acceptance.
Never fabricates trajectories.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.modal_sim_infra import (  # noqa: E402
    HumanApprovalGate,
    NvidiaEulaAcceptanceRecord,
    apply_nvidia_eula_env_after_validation,
)
from probe1_3d.trajectory_collector import (  # noqa: E402
    build_physical_variation_matrix,
    collect_franka_peginhole_trajectories,
)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class CollectionProgressTracker:
    """Persist stage-by-stage collection progress atomically and flush stdout markers."""

    def __init__(self, *, job_id: str, output_dir: Path) -> None:
        self.job_id = job_id
        self.output_dir = output_dir
        self.progress_path = output_dir / "collection_progress.json"
        self.started_monotonic = time.monotonic()
        self.completed_stages: List[str] = []
        self.current_stage = "process_start"
        self.episode_id: Optional[str] = None
        self.history: List[Dict[str, Any]] = []
        self.last_error: Optional[str] = None
        self.last_exception_type: Optional[str] = None
        self.last_traceback: Optional[str] = None
        self.failed_at_stage: Optional[str] = None
        self.last_successful_stage: Optional[str] = None
        self.last_operation_duration_ms: Optional[float] = None
        self.last_operation_entered: Optional[str] = None

    def record(
        self,
        stage: str,
        episode_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self.current_stage and self.current_stage not in self.completed_stages and self.current_stage != stage:
            self.completed_stages.append(self.current_stage)
        self.current_stage = stage
        if episode_id is not None:
            self.episode_id = episode_id
        det = details or {}
        if det.get("last_operation_entered"):
            self.last_operation_entered = str(det["last_operation_entered"])
        if det.get("success") is True:
            self.last_successful_stage = stage
        if det.get("exception_type") or det.get("traceback") or det.get("error"):
            self.last_error = det.get("error") or self.last_error
            self.last_exception_type = det.get("exception_type") or self.last_exception_type
            self.last_traceback = det.get("traceback") or self.last_traceback
            self.failed_at_stage = det.get("failed_at_stage") or stage
            self.last_operation_duration_ms = det.get("duration_ms")
        elif det.get("duration_ms") is not None:
            self.last_operation_duration_ms = det.get("duration_ms")
        now_utc = datetime.now(timezone.utc).isoformat()
        entry = {
            "timestamp_utc": now_utc,
            "utc_timestamp": now_utc,
            "perf_counter": round(time.perf_counter(), 6),
            "duration_ms": det.get("duration_ms") if det.get("duration_ms") is not None else self.last_operation_duration_ms,
            "job_id": self.job_id,
            "current_stage": stage,
            "elapsed_seconds": round(time.monotonic() - self.started_monotonic, 3),
            "episode_id": self.episode_id,
            "success": det.get("success"),
            "last_error": self.last_error,
            "exception_type": self.last_exception_type,
            "traceback": self.last_traceback,
            "failed_at_stage": self.failed_at_stage,
            "last_successful_stage": self.last_successful_stage,
            "last_operation_entered": self.last_operation_entered,
            "details": det,
        }
        self.history.append(entry)
        payload = {
            **entry,
            "completed_stages": list(self.completed_stages),
            "history": self.history[-80:],
        }
        _atomic_write_json(self.progress_path, payload)
        dur_str = f" duration_ms={entry['duration_ms']}" if entry["duration_ms"] is not None else ""
        print(
            f"[HOROS][STAGE] ts={entry['utc_timestamp']} stage={stage} job_id={self.job_id} "
            f"elapsed={entry['elapsed_seconds']}s episode_id={self.episode_id}{dur_str}",
            file=sys.stderr,
            flush=True,
        )


def main(argv: Optional[list[str]] = None) -> int:
    t_start = time.monotonic()
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 0.4.3 Trajectory Collection")
    parser.add_argument("--job-id", default="phase043-local")
    parser.add_argument("--mode", choices=("smoke", "pilot", "full"), default="smoke")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "Research-003" / "experiments" / "phase0_4_3_collection",
    )
    parser.add_argument("--enable-cameras", action="store_true")
    parser.add_argument("--physics-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--accept-nvidia-eula", action="store_true")
    parser.add_argument("--approve-remote-image-build", action="store_true")
    parser.add_argument("--approve-existing-image-use", action="store_true")
    parser.add_argument("--approve-gpu-provisioning", action="store_true")
    parser.add_argument("--approve-paid-job-execution", action="store_true")
    parser.add_argument("--approve-remote-artifact-write", action="store_true")
    parser.add_argument("--approver", default="")
    parser.add_argument("--eula-accepted-at", default="")
    parser.add_argument("--eula-version", default="NVIDIA-Isaac-Sim-5.1.0-EULA")
    parser.add_argument("--eula-source", default="cli_explicit_flag")
    args = parser.parse_args(argv)

    matrix_mode = "pilot" if args.mode == "smoke" else args.mode
    specs = build_physical_variation_matrix(mode=matrix_mode)
    if args.mode == "smoke":
        specs = specs[:1]

    eula_record = (
        NvidiaEulaAcceptanceRecord(
            accepted=args.accept_nvidia_eula,
            approver_identity=args.approver or None,
            accepted_at_utc=args.eula_accepted_at or None,
            eula_version=args.eula_version,
            acceptance_source=args.eula_source,
        )
        if args.accept_nvidia_eula or args.eula_accepted_at
        else None
    )
    gate = HumanApprovalGate(
        nvidia_eula_accepted=args.accept_nvidia_eula,
        approve_remote_image_build=args.approve_remote_image_build,
        approve_existing_image_use=args.approve_existing_image_use,
        approve_gpu_provisioning=args.approve_gpu_provisioning,
        approve_paid_job_execution=args.approve_paid_job_execution,
        approve_remote_artifact_write=args.approve_remote_artifact_write,
        approver_identity=args.approver or None,
        eula_record=eula_record,
    )

    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "DRY_RUN",
                    "mode": args.mode,
                    "num_specs": len(specs),
                    "output_dir": str(args.output_dir),
                    "note": "Pass --execute and all 5 approval flags to run live Isaac Sim collection.",
                },
                indent=2,
            )
        )
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tracker = CollectionProgressTracker(job_id=args.job_id, output_dir=args.output_dir)
    tracker.started_monotonic = t_start
    tracker.record("process_start")
    tracker.record("cli_parsed", details={"mode": args.mode, "num_specs": len(specs)})

    try:
        tracker.record("backend_preflight")
        if args.approve_existing_image_use and not args.approve_remote_image_build:
            gate.require_for_existing_image_execution()
        else:
            gate.require_all_live_approvals()
        apply_nvidia_eula_env_after_validation(gate)
        enable_cams = bool(args.enable_cameras and not args.physics_only)
        result = collect_franka_peginhole_trajectories(
            specs,
            output_dir=args.output_dir,
            execute_live=True,
            nvidia_eula_accepted=True,
            enable_cameras=enable_cams,
            progress_cb=tracker.record,
        )
    except (PermissionError, RuntimeError, ValueError, Exception) as exc:
        tb_text = traceback.format_exc()
        print(f"[HOROS][COLLECTION_FAIL] stage={tracker.current_stage}\n{tb_text}", file=sys.stderr, flush=True)
        tracker.record(
            "failed",
            details={
                "success": False,
                "exception_type": type(exc).__name__,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": tb_text,
                "failed_at_stage": tracker.current_stage,
            },
        )
        print(json.dumps({"status": "BLOCKED" if isinstance(exc, PermissionError) else "FAIL", "reason": str(exc)}, indent=2))
        return 1

    tracker.record("process_complete", details={"num_episodes": len(result["episodes"])})
    print(
        json.dumps(
            {
                "status": "COMPLETED" if result["quality_report"].passed else "QUALITY_FAILED",
                "num_episodes": len(result["episodes"]),
                "manifest_path": result["manifest_path"],
                "manifest_sidecar_path": result["manifest_sidecar_path"],
                "quality_passed": result["quality_report"].passed,
                "shutdown_status": result.get("shutdown_status"),
            },
            indent=2,
        )
    )
    rc = 0 if result["quality_report"].passed else 1
    if (result.get("shutdown_status") or {}).get("shutdown_timed_out"):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
