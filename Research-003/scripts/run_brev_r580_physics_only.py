#!/usr/bin/env python3
"""HOROS PROBE-1 — Phase 0.4.10 Fail-Closed Brev Stage A-C Physics-Only Entrypoint.

Defaults to dry-run (`BLOCKED_BY_APPROVAL`, $0.00 spent, zero GPU provisioning).
Enforces the proposed $5.00 USD ceiling and 75-minute wall-clock deadline from
`phase0410_budget_guard.py` alongside `HumanApprovalGate` and `NvidiaEulaAcceptanceRecord`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from probe1_3d.modal_sim_infra import (  # noqa: E402
    HumanApprovalGate,
    NvidiaEulaAcceptanceRecord,
)
from probe1_3d.phase0410_budget_guard import (  # noqa: E402
    AUTHORIZATION_STATUS,
    PROPOSED_MAX_SPEND_USD,
    PROPOSED_MAX_WALL_CLOCK_MINUTES,
    StageACBudgetConfig,
)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Brev R580 Physics-Only Guarded Runner")
    parser.add_argument("--instance-name", default="horos-probe1-r580-phys")
    parser.add_argument("--hourly-rate-usd", type=float, default=None)
    parser.add_argument("--max-spend-usd", type=float, default=PROPOSED_MAX_SPEND_USD)
    parser.add_argument("--max-wall-clock-minutes", type=int, default=PROPOSED_MAX_WALL_CLOCK_MINUTES)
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

    cfg = StageACBudgetConfig(
        max_spend_usd=args.max_spend_usd,
        max_wall_clock_seconds=args.max_wall_clock_minutes * 60,
        hourly_rate_usd=args.hourly_rate_usd,
    )

    eula_record = (
        NvidiaEulaAcceptanceRecord(
            accepted=True,
            approver_identity=args.approver or None,
            accepted_at_utc=args.eula_accepted_at or None,
            eula_version=args.eula_version,
            acceptance_source=args.eula_source,
        )
        if args.accept_nvidia_eula
        else None
    )
    gate = HumanApprovalGate(
        nvidia_eula_accepted=bool(args.accept_nvidia_eula),
        approve_remote_image_build=bool(args.approve_remote_image_build),
        approve_gpu_provisioning=bool(args.approve_gpu_provisioning),
        approve_paid_job_execution=bool(args.approve_paid_job_execution),
        approve_remote_artifact_write=bool(args.approve_remote_artifact_write),
        approver_identity=args.approver or None,
        eula_record=eula_record,
    )

    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "DRY_RUN_ONLY",
                    "authorization_status": AUTHORIZATION_STATUS,
                    "gpu_provisioned": False,
                    "cloud_spend_usd": 0.0,
                    "config": asdict(cfg),
                    "reason": "Dry-run mode: pass --execute, verified --hourly-rate-usd, and all 5 human approvals.",
                },
                indent=2,
            )
        )
        return 0

    try:
        gate.require_all_live_approvals()
        gate.require_valid_eula_record()
        cfg.validate_pricing()
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "BLOCKED_BY_APPROVAL",
                    "authorization_status": AUTHORIZATION_STATUS,
                    "gpu_provisioned": False,
                    "cloud_spend_usd": 0.0,
                    "reason": str(exc),
                },
                indent=2,
            )
        )
        return 1

    # Even when authorized, live Brev provisioning must be explicitly confirmed by operator workflow.
    print(
        json.dumps(
            {
                "status": "READY_FOR_STAGE_AC_PROVISIONING",
                "authorization_status": "AUTHORIZED_BY_CLI_FLAGS",
                "gpu_provisioned": False,
                "cloud_spend_usd": 0.0,
                "config": asdict(cfg),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
