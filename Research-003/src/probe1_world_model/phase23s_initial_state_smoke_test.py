"""Phase 2.3S — Dedicated initial-state smoke test (zero controller actions, zero episodes).

Verifies that the live Isaac Lab Franka 9-DoF articulation can be initialized to
``probe1_initial_state_contract_v1.0`` (EXPLICIT_HOME_ZERO_VEL) and independently
read back before any controller invocation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional

from probe1_world_model.phase20_sim_runner import probe_simulator_runtime
from probe1_world_model.phase21_episode_collector import IsaacLabFrankaBackend
from probe1_world_model.phase23r_initial_state import (
    INITIAL_STATE_CONTRACT_VERSION,
    InitialStateContract,
    InitialStateStrategy,
    apply_deterministic_initial_state,
)


def run_initial_state_smoke_test(
    *,
    owner_approved: bool = False,
    eula_accepted: bool = False,
    runtime_report: Optional[Dict[str, Any]] = None,
    backend: Optional[Any] = None,
    allow_forced_exit: bool = False,
    exit_fn: Callable[[int], Any] = os._exit,
) -> Dict[str, Any]:
    """Execute one fail-closed initial-state verification diagnostic."""
    rt = runtime_report if runtime_report is not None else probe_simulator_runtime()
    base: Dict[str, Any] = {
        "kind": "INITIAL_STATE_SMOKE_TEST",
        "initial_state_contract_version": INITIAL_STATE_CONTRACT_VERSION,
        "initial_state_strategy": InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL.value,
        "initial_state_applied": False,
        "initial_state_readback_verified": False,
        "arm_joint_ids": None,
        "finger_joint_ids": None,
        "q_rad": None,
        "dq_rad_s": None,
        "finger_positions_m": None,
        "finger_velocities_m_s": None,
        "position_limits_verified": False,
        "velocity_limits_verified": False,
        "controller_invocation_count": 0,
        "physics_substeps_executed": 0,
        "live_episode_collected": False,
        "training_occurred": False,
        "persistent_volume_written": False,
        "shutdown_mode": "NOT_STARTED",
    }
    if not owner_approved or not eula_accepted:
        return dict(base, status="OWNER_APPROVAL_REQUIRED")
    if rt.get("runtime_verdict") != "SIMULATOR_RUNTIME_READY":
        return dict(base, status="BLOCKED", reason=f"Runtime not ready: {rt.get('runtime_verdict')}")

    active_backend = backend if backend is not None else IsaacLabFrankaBackend(headless=True)
    init_res: Optional[Dict[str, Any]] = None
    failure_error: Optional[str] = None
    shutdown_info: Dict[str, Any] = {"shutdown_ok": False, "shutdown_timed_out": False}
    try:
        startup_info = active_backend.start()
        sim_ctx = getattr(active_backend, "_sim_ctx", None)
        if sim_ctx is not None and hasattr(sim_ctx, "reset"):
            sim_ctx.reset()
        franka = getattr(active_backend, "_franka", None)
        joint_names = list(startup_info.get("joint_names", []))
        contract = InitialStateContract(
            strategy=InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL,
            readback_atol=1e-6,
        )
        init_res = apply_deterministic_initial_state(
            franka=franka,
            joint_names=joint_names,
            contract=contract,
        )
    except Exception as exc:
        failure_error = f"{type(exc).__name__}: {exc}"
    finally:
        shutdown_info = active_backend.shutdown()

    validation = (init_res or {}).get("validation") or {}
    applied = bool(init_res and init_res.get("applied"))
    verified = bool(failure_error is None and applied and validation.get("valid"))
    shutdown_ok = bool(shutdown_info.get("shutdown_ok"))
    shutdown_timed_out = bool(shutdown_info.get("shutdown_timed_out"))
    should_force_exit = bool(allow_forced_exit and verified and shutdown_timed_out and not shutdown_ok)

    if verified and shutdown_ok:
        status = "INITIAL_STATE_QUALIFIED"
        shutdown_mode = "GRACEFUL"
    elif should_force_exit:
        status = "INITIAL_STATE_QUALIFIED_WITH_FORCED_EXIT"
        shutdown_mode = "FORCED_EXIT"
    else:
        status = "BLOCKED"
        shutdown_mode = "GRACEFUL" if shutdown_ok else "SHUTDOWN_INCOMPLETE"

    result: Dict[str, Any] = dict(
        base,
        status=status,
        failure_error=failure_error,
        initial_state_applied=applied,
        initial_state_readback_verified=verified,
        arm_joint_ids=(init_res or {}).get("arm_joint_ids"),
        finger_joint_ids=(init_res or {}).get("finger_joint_ids"),
        q_rad=validation.get("q_rad"),
        dq_rad_s=validation.get("dq_rad_s"),
        finger_positions_m=(init_res or {}).get("finger_positions_m"),
        finger_velocities_m_s=(init_res or {}).get("finger_velocities_m_s"),
        position_limits_verified=bool(validation.get("position_within_limits")),
        velocity_limits_verified=bool(validation.get("velocity_within_limits")),
        state_shape=(init_res or {}).get("state_shape"),
        state_dtype=(init_res or {}).get("state_dtype"),
        vel_dtype=(init_res or {}).get("vel_dtype"),
        device=(init_res or {}).get("device"),
        shutdown_info=shutdown_info,
        shutdown_mode=shutdown_mode,
        forced_exit_requested=should_force_exit,
        verdicts={
            "INITIAL_STATE_APPLIED": applied,
            "INITIAL_STATE_READBACK_VERIFIED": verified,
            "CLEAN_SHUTDOWN_VERIFIED": shutdown_ok,
            "BOUNDED_SHUTDOWN_FORCED_EXIT": should_force_exit,
        },
    )

    if should_force_exit:
        print(json.dumps(result, indent=2), flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        exit_fn(0)
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 2.3S initial-state smoke test.")
    parser.add_argument("--owner-approved", action="store_true")
    parser.add_argument("--eula-accepted", action="store_true")
    parser.add_argument("--allow-forced-exit", action="store_true")
    args = parser.parse_args(argv)

    res = run_initial_state_smoke_test(
        owner_approved=args.owner_approved,
        eula_accepted=args.eula_accepted,
        allow_forced_exit=args.allow_forced_exit,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0 if res["status"] == "INITIAL_STATE_QUALIFIED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
