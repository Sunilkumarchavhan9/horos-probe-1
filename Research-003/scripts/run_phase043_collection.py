#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.4.3 Live Trajectory Collection Runner.

Defaults to dry-run (`BLOCKED_BY_APPROVAL`). Live Isaac Sim 5.1.0 execution
requires explicit human approval flags and validated NVIDIA EULA acceptance.
Never fabricates trajectories.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.experiment01_protocol import (  # noqa: E402
    EXP01_SCHEMA_VERSION,
    TrajectoryWindowRef,
    build_leakage_free_exp01_splits,
)
from probe1_3d.modal_sim_infra import (  # noqa: E402
    HumanApprovalGate,
    NvidiaEulaAcceptanceRecord,
    apply_nvidia_eula_env_after_validation,
)
from probe1_3d.phase03g_qualification import write_detached_sha256_manifest  # noqa: E402
from probe1_3d.trajectory_collector import (  # noqa: E402
    DEFAULT_EPISODE_STEPS,
    EpisodeCollectionSpec,
    build_physical_variation_matrix,
    collect_franka_peginhole_trajectories,
    validate_episode_steps,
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


def group_specs_by_scene_hash(
    specs: Sequence[EpisodeCollectionSpec],
) -> List[Tuple[str, List[EpisodeCollectionSpec]]]:
    """Group specs by unique environment_config_hash(), rejecting duplicate episode IDs."""
    seen_ep_ids: set[str] = set()
    groups: Dict[str, List[EpisodeCollectionSpec]] = {}
    for sp in specs:
        if sp.episode_id in seen_ep_ids:
            raise ValueError(f"Duplicate episode_id in collection plan: {sp.episode_id!r}")
        seen_ep_ids.add(sp.episode_id)
        h = sp.environment_config_hash()
        groups.setdefault(h, []).append(sp)
    return list(groups.items())


def _terminate_child_tree(proc: subprocess.Popen[str], *, grace_seconds: float = 5.0) -> None:
    try:
        if os.name != "nt" and hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=grace_seconds)
        return
    except Exception:
        pass
    try:
        if os.name != "nt" and hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=5.0)
    except Exception:
        pass


def run_isolated_pilot_orchestration(
    *,
    specs: Sequence[EpisodeCollectionSpec],
    args: argparse.Namespace,
    tracker: CollectionProgressTracker,
    spawn_fn: Optional[Callable[..., Any]] = None,
) -> int:
    """Run one isolated simulator subprocess per unique scene_hash and reconcile all outcomes."""
    groups = group_specs_by_scene_hash(specs)
    out_dir = Path(args.output_dir)
    episodes_dir = out_dir / "episodes"
    workers_root = out_dir / "workers"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    workers_root.mkdir(parents=True, exist_ok=True)

    completed_episodes: List[Dict[str, Any]] = []
    config_verifications: List[Dict[str, Any]] = []
    incomplete_episodes: List[Dict[str, Any]] = []
    worker_summaries: List[Dict[str, Any]] = []
    seen_completed_ids: set[str] = set()

    resolved_episode_steps = validate_episode_steps(
        int(getattr(args, "episode_steps", specs[0].num_steps if specs else DEFAULT_EPISODE_STEPS))
    )
    for idx, (scene_hash, group_specs) in enumerate(groups):
        short_hash = scene_hash[:12]
        worker_dir = workers_root / f"{idx:02d}_{short_hash}"
        worker_dir.mkdir(parents=True, exist_ok=True)
        stdout_log = worker_dir / "worker.stdout.log"
        stderr_log = worker_dir / "worker.stderr.log"

        for sp in group_specs:
            dest_h5 = episodes_dir / f"{sp.episode_id}.h5"
            if dest_h5.exists():
                raise ValueError(f"Conflicting episode artifact already exists: {dest_h5}")

        tracker.record(
            "worker_spawn",
            group_specs[0].episode_id,
            {
                "worker_index": idx,
                "scene_hash": scene_hash,
                "episode_ids": [s.episode_id for s in group_specs],
            },
        )

        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--job-id",
            f"{args.job_id}-w{idx:02d}",
            "--mode",
            args.mode,
            "--episode-steps",
            str(resolved_episode_steps),
            "--output-dir",
            str(worker_dir),
            "--worker-scene-hash",
            scene_hash,
            "--execute",
        ]
        if args.physics_only:
            cmd.append("--physics-only")
        if args.enable_cameras:
            cmd.append("--enable-cameras")
        if args.accept_nvidia_eula:
            cmd.append("--accept-nvidia-eula")
        if args.approve_remote_image_build:
            cmd.append("--approve-remote-image-build")
        if args.approve_existing_image_use:
            cmd.append("--approve-existing-image-use")
        if args.approve_gpu_provisioning:
            cmd.append("--approve-gpu-provisioning")
        if args.approve_paid_job_execution:
            cmd.append("--approve-paid-job-execution")
        if args.approve_remote_artifact_write:
            cmd.append("--approve-remote-artifact-write")
        if args.approver:
            cmd.extend(["--approver", args.approver])
        if args.eula_accepted_at:
            cmd.extend(["--eula-accepted-at", args.eula_accepted_at])
        if args.eula_version:
            cmd.extend(["--eula-version", args.eula_version])
        if args.eula_source:
            cmd.extend(["--eula-source", args.eula_source])

        t_w0 = time.monotonic()
        timed_out = False
        returncode = 1
        if spawn_fn is not None:
            res = spawn_fn(
                cmd=cmd,
                worker_dir=worker_dir,
                scene_hash=scene_hash,
                group_specs=group_specs,
                timeout=float(args.child_timeout_seconds),
                stdout_log=stdout_log,
                stderr_log=stderr_log,
            )
            returncode = int(res.get("returncode", 1))
            timed_out = bool(res.get("timed_out", False))
        else:
            popen_kwargs: Dict[str, Any] = {}
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True
            with stdout_log.open("w", encoding="utf-8") as out_fh, stderr_log.open("w", encoding="utf-8") as err_fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(REPO_ROOT),
                    stdout=out_fh,
                    stderr=err_fh,
                    text=True,
                    **popen_kwargs,
                )
                try:
                    returncode = proc.wait(timeout=float(args.child_timeout_seconds))
                except subprocess.TimeoutExpired:
                    timed_out = True
                    returncode = 124
                    _terminate_child_tree(proc, grace_seconds=5.0)
                    err_fh.write(
                        f"\n[HOROS][ORCHESTRATOR] Worker {short_hash} timed out after {args.child_timeout_seconds}s.\n"
                    )
                out_fh.flush()
                err_fh.flush()

        w_elapsed = round(time.monotonic() - t_w0, 3)
        w_manifest_path = worker_dir / "collection_manifest.json"
        w_manifest: Optional[Dict[str, Any]] = None
        if w_manifest_path.exists():
            try:
                w_manifest = json.loads(w_manifest_path.read_text(encoding="utf-8"))
            except Exception:
                w_manifest = None

        reconciled_ids: set[str] = set()
        if not timed_out and returncode == 0 and w_manifest is not None:
            w_eps = {str(r["episode_id"]): r for r in (w_manifest.get("episodes") or []) if "episode_id" in r}
            w_vers = {
                str(v["episode_id"]): v for v in (w_manifest.get("config_verifications") or []) if "episode_id" in v
            }
            for sp in group_specs:
                rec = w_eps.get(sp.episode_id)
                src_h5 = Path(rec["hdf5_path"]) if rec and "hdf5_path" in rec else (worker_dir / "episodes" / f"{sp.episode_id}.h5")
                if rec is None or not src_h5.exists() or sp.episode_id in seen_completed_ids:
                    incomplete_episodes.append(
                        {
                            "episode_id": sp.episode_id,
                            "config_id": scene_hash,
                            "status": "INVALID",
                            "reason": "duplicate_or_missing_worker_episode",
                            "worker_dir": str(worker_dir),
                        }
                    )
                    continue
                dest_h5 = episodes_dir / f"{sp.episode_id}.h5"
                shutil.copy2(src_h5, dest_h5)
                rec_copy = {**rec, "hdf5_path": str(dest_h5)}
                completed_episodes.append(rec_copy)
                seen_completed_ids.add(sp.episode_id)
                reconciled_ids.add(sp.episode_id)
                if sp.episode_id in w_vers:
                    config_verifications.append(w_vers[sp.episode_id])
        else:
            status_label = "INTERRUPTED" if timed_out else "FAILED"
            for sp in group_specs:
                incomplete_episodes.append(
                    {
                        "episode_id": sp.episode_id,
                        "config_id": scene_hash,
                        "status": status_label,
                        "returncode": returncode,
                        "timed_out": timed_out,
                        "worker_dir": str(worker_dir),
                    }
                )

        worker_summaries.append(
            {
                "worker_index": idx,
                "scene_hash": scene_hash,
                "episode_ids": [s.episode_id for s in group_specs],
                "reconciled_episode_ids": sorted(reconciled_ids),
                "returncode": returncode,
                "timed_out": timed_out,
                "elapsed_seconds": w_elapsed,
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
            }
        )
        tracker.record(
            "worker_complete" if len(reconciled_ids) == len(group_specs) else "worker_failed",
            group_specs[-1].episode_id,
            {
                "worker_index": idx,
                "scene_hash": scene_hash,
                "returncode": returncode,
                "timed_out": timed_out,
                "duration_ms": round(w_elapsed * 1000.0, 3),
                "success": len(reconciled_ids) == len(group_specs),
            },
        )

    # Reconcile splits across completed episodes (only if >= 3 unique configs exist)
    unique_cfgs = sorted({str(r["group_id"]) for r in completed_episodes if r.get("group_id")})
    splits_summary: Dict[str, Any] = {"train": [], "val": [], "test": []}
    if len(unique_cfgs) >= 3:
        n_test = max(1, len(unique_cfgs) // 6)
        n_val = max(1, len(unique_cfgs) // 6)
        test_cfgs = set(unique_cfgs[-n_test:])
        val_cfgs = set(unique_cfgs[-(n_test + n_val) : -n_test])
        windows = [
            TrajectoryWindowRef(
                window_id=f"{r['episode_id']}_w0",
                episode_id=str(r["episode_id"]),
                trajectory_id=str(r["episode_id"]),
                environment_config_hash=str(r["group_id"]),
                obs_start_step=0,
                obs_end_step=2,
                pred_start_step=3,
                pred_end_step=max(4, int(r.get("num_obs_frames", 10)) - 1),
            )
            for r in completed_episodes
        ]
        splits_obj = build_leakage_free_exp01_splits(
            windows, val_configs=val_cfgs, held_out_test_configs=test_cfgs
        )
        splits_summary = {k: [asdict(w) for w in v] for k, v in splits_obj.items()}

    all_complete = len(incomplete_episodes) == 0 and len(completed_episodes) == len(specs)
    manifest_path = out_dir / "collection_manifest.json"
    manifest_sidecar = out_dir / "collection_manifest.manifest.json"
    manifest_obj = {
        "schema_version": EXP01_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "orchestration_mode": "isolated_subprocess_per_scene_hash",
        "episode_steps": resolved_episode_steps,
        "planned_episodes": len(specs),
        "num_episodes": len(completed_episodes),
        "num_incomplete_episodes": len(incomplete_episodes),
        "quality_report": {
            "passed": all_complete,
            "all_planned_episodes_collected": all_complete,
            "unique_configs_collected": len(unique_cfgs),
        },
        "splits": splits_summary,
        "config_verifications": config_verifications,
        "episodes": completed_episodes,
        "incomplete_episodes": incomplete_episodes,
        "workers": worker_summaries,
    }
    _atomic_write_json(manifest_path, manifest_obj)
    write_detached_sha256_manifest(report_path=manifest_path, manifest_path=manifest_sidecar)
    tracker.record("process_complete", details={"num_episodes": len(completed_episodes), "incomplete": len(incomplete_episodes)})

    print(
        json.dumps(
            {
                "status": "COMPLETED" if all_complete else "PARTIAL_OR_FAILED",
                "num_episodes": len(completed_episodes),
                "num_incomplete_episodes": len(incomplete_episodes),
                "manifest_path": str(manifest_path),
                "manifest_sidecar_path": str(manifest_sidecar),
                "quality_passed": all_complete,
            },
            indent=2,
        )
    )
    return 0 if all_complete else 1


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
    parser.add_argument("--worker-scene-hash", default="")
    parser.add_argument("--child-timeout-seconds", type=float, default=90.0)
    parser.add_argument(
        "--episode-steps",
        type=int,
        default=DEFAULT_EPISODE_STEPS,
        help=f"Control steps per episode at 100 Hz (default {DEFAULT_EPISODE_STEPS}).",
    )
    args = parser.parse_args(argv)
    args.episode_steps = validate_episode_steps(args.episode_steps)

    matrix_mode = "pilot" if args.mode == "smoke" else args.mode
    specs = build_physical_variation_matrix(mode=matrix_mode, episode_steps=args.episode_steps)
    if args.mode == "smoke":
        specs = specs[:1]
    if args.worker_scene_hash:
        specs = [sp for sp in specs if sp.environment_config_hash() == args.worker_scene_hash]
        if not specs:
            raise ValueError(f"No episodes matched --worker-scene-hash={args.worker_scene_hash!r}")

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
                    "episode_steps": args.episode_steps,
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
        if not args.worker_scene_hash and len({s.environment_config_hash() for s in specs}) > 1:
            return run_isolated_pilot_orchestration(specs=specs, args=args, tracker=tracker)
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
