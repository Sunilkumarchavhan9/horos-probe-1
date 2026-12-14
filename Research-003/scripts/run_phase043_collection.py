#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.4.3 Live Trajectory Collection Runner.

Defaults to dry-run (`BLOCKED_BY_APPROVAL`). Live Isaac Sim 5.1.0 execution
requires explicit human approval flags and validated NVIDIA EULA acceptance.
Never fabricates trajectories.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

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


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 0.4.3 Trajectory Collection")
    parser.add_argument("--mode", choices=("smoke", "pilot", "full"), default="smoke")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "Research-003" / "experiments" / "phase0_4_3_collection",
    )
    parser.add_argument("--enable-cameras", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--accept-nvidia-eula", action="store_true")
    parser.add_argument("--approve-remote-image-build", action="store_true")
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

    try:
        gate.require_all_live_approvals()
        apply_nvidia_eula_env_after_validation(gate)
        result = collect_franka_peginhole_trajectories(
            specs,
            output_dir=args.output_dir,
            execute_live=True,
            nvidia_eula_accepted=True,
            enable_cameras=args.enable_cameras,
        )
    except (PermissionError, RuntimeError, ValueError) as exc:
        print(json.dumps({"status": "BLOCKED", "reason": str(exc)}, indent=2))
        return 1

    print(
        json.dumps(
            {
                "status": "COMPLETED" if result["quality_report"].passed else "QUALITY_FAILED",
                "num_episodes": len(result["episodes"]),
                "manifest_path": result["manifest_path"],
                "manifest_sidecar_path": result["manifest_sidecar_path"],
                "quality_passed": result["quality_report"].passed,
            },
            indent=2,
        )
    )
    return 0 if result["quality_report"].passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
