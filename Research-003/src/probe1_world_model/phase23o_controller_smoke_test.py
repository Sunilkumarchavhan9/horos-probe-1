"""Phase 2.3O — Single-action live Franka controller smoke test (NOT an episode collection).

Executes exactly:
  1. Runtime & provenance gate (SIMULATOR_RUNTIME_READY)
  2. Isaac Sim + Franka scene + pinned Smoke-25 controller initialization
  3. Read actual pre-action simulator observations
  4. Invoke FrankaPegInHoleController.compute_action() EXACTLY ONCE
  5. Validate the (1, 7) arm action & apply to the 7 arm joints
  6. Execute EXACTLY 5 physics substeps @ 500 Hz
  7. Read post-action telemetry (never fabricating missing values)
  8. Bounded shutdown; optional subprocess-only forced exit after report flush

Never creates an episode_id, episode artifact, dataset, or training checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from probe1_world_model.phase20_sim_runner import (
    EXPECTED_SUBSTEPS_PER_CONTROL,
    probe_simulator_runtime,
)
from probe1_world_model.phase21_episode_collector import IsaacLabFrankaBackend

CANONICAL_SEED = 3402026
CANONICAL_HORIZON_STEPS = 400
CANONICAL_HOLE_OFFSET_XY_M = [-0.00359, 0.0144]
CONTROLLER_COMMIT = "e6fe623991d75dbd87630bd0a3560fccd5a14315"


def run_controller_smoke_test(
    *,
    owner_approved: bool = False,
    eula_accepted: bool = False,
    runtime_report: Optional[Dict[str, Any]] = None,
    backend: Optional[Any] = None,
    allow_forced_exit: bool = False,
    exit_fn: Callable[[int], Any] = os._exit,
) -> Dict[str, Any]:
    """Execute one fail-closed live controller action smoke test."""
    rt = runtime_report if runtime_report is not None else probe_simulator_runtime()
    empty_verdicts = {
        "ISAAC_SIM_RUNTIME_READY": False,
        "FRANKA_SCENE_READY": False,
        "FRANKA_BACKEND_READY": False,
        "CONTROLLER_INITIALIZED": False,
        "CONTROLLER_ACTION_COMPUTED": False,
        "CONTROLLER_ACTION_VALIDATED": False,
        "CONTROLLER_ACTION_APPLIED": False,
        "PHYSICS_SUBSTEPS_COMPLETED": False,
        "POST_ACTION_TELEMETRY_VERIFIED": False,
        "CLEAN_SHUTDOWN_VERIFIED": False,
        "BOUNDED_SHUTDOWN_FORCED_EXIT": False,
    }
    if not owner_approved or not eula_accepted:
        return {
            "status": "OWNER_APPROVAL_REQUIRED",
            "kind": "SINGLE_ACTION_CONTROLLER_SMOKE_TEST",
            "controller_commit": CONTROLLER_COMMIT,
            "live_episode_collected": False,
            "training_occurred": False,
            "persistent_volume_written": False,
            "verdicts": empty_verdicts,
        }
    if rt.get("runtime_verdict") != "SIMULATOR_RUNTIME_READY":
        return {
            "status": "BLOCKED",
            "kind": "SINGLE_ACTION_CONTROLLER_SMOKE_TEST",
            "reason": f"Runtime not ready: {rt.get('runtime_verdict')}",
            "blockers": rt.get("blockers", []),
            "controller_commit": CONTROLLER_COMMIT,
            "live_episode_collected": False,
            "training_occurred": False,
            "persistent_volume_written": False,
            "verdicts": empty_verdicts,
        }

    active_backend = backend if backend is not None else IsaacLabFrankaBackend(headless=True)
    startup_info: Dict[str, Any] = {}
    reset_info: Dict[str, Any] = {}
    frame: Optional[Dict[str, Any]] = None
    failure_stage: Optional[str] = None
    failure_error: Optional[str] = None
    shutdown_info: Dict[str, Any] = {"shutdown_ok": False, "shutdown_timed_out": False}

    try:
        startup_info = active_backend.start()
        reset_info = active_backend.reset_episode(
            {
                "seed": CANONICAL_SEED,
                "horizon_steps": CANONICAL_HORIZON_STEPS,
                "hole_offset_xy_m": CANONICAL_HOLE_OFFSET_XY_M,
            }
        )
        frame = active_backend.step_control(0, EXPECTED_SUBSTEPS_PER_CONTROL)
    except Exception as exc:
        failure_stage = "controller_smoke_execution"
        failure_error = f"{type(exc).__name__}: {exc}"
    finally:
        shutdown_info = active_backend.shutdown()

    scene_ok = bool(startup_info.get("scene_spec_present") and len(startup_info.get("joint_names", [])) >= 7)
    ctrl_init_ok = bool(reset_info.get("reset_ok"))
    inv_count = int(frame.get("controller_invocation_count", 0)) if isinstance(frame, dict) else 0
    action_computed_ok = frame is not None and inv_count == 1
    q_tgt = frame.get("q_target_rad") if isinstance(frame, dict) else None
    action_valid_ok = (
        action_computed_ok
        and isinstance(q_tgt, list)
        and len(q_tgt) == 7
        and all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in q_tgt)
    )
    substeps_ok = (
        isinstance(frame, dict)
        and frame.get("simulation_step") == EXPECTED_SUBSTEPS_PER_CONTROL
    )
    post_telem_ok = (
        substeps_ok
        and isinstance(frame.get("q_rad"), list) and len(frame["q_rad"]) == 7
        and isinstance(frame.get("dq_rad_s"), list) and len(frame["dq_rad_s"]) == 7
    )
    shutdown_ok = bool(shutdown_info.get("shutdown_ok"))
    shutdown_timed_out = bool(shutdown_info.get("shutdown_timed_out"))

    core_ok = (
        failure_error is None
        and scene_ok
        and ctrl_init_ok
        and action_computed_ok
        and action_valid_ok
        and substeps_ok
        and post_telem_ok
    )
    should_force_exit = bool(allow_forced_exit and core_ok and shutdown_timed_out and not shutdown_ok)

    if core_ok and shutdown_ok:
        status = "QUALIFIED"
    elif should_force_exit:
        status = "CONTROLLER_SMOKE_QUALIFIED_WITH_FORCED_EXIT"
    else:
        status = "BLOCKED"

    action_summary: Optional[Dict[str, Any]] = None
    if action_valid_ok and isinstance(q_tgt, list) and isinstance(frame, dict):
        arr = np.asarray(q_tgt, dtype=np.float64)
        action_summary = {
            "shape": [1, 7],
            "norm": round(float(np.linalg.norm(arr)), 6),
            "min_rad": round(float(arr.min()), 6),
            "max_rad": round(float(arr.max()), 6),
            "task_stage": frame.get("task_stage"),
            "operational_mode": frame.get("operational_mode"),
            "arm_joint_ids": frame.get("arm_joint_ids"),
        }

    result: Dict[str, Any] = {
        "status": status,
        "kind": "SINGLE_ACTION_CONTROLLER_SMOKE_TEST",
        "controller_commit": CONTROLLER_COMMIT,
        "controller_invocation_count": inv_count,
        "physics_substeps_executed": int(frame["simulation_step"]) if isinstance(frame, dict) and isinstance(frame.get("simulation_step"), int) else 0,
        "failure_stage": failure_stage,
        "failure_error": failure_error,
        "runtime": rt,
        "startup_info": startup_info,
        "pre_action_state": {
            "q_rad": reset_info.get("initial_q_rad"),
            "dq_rad_s": reset_info.get("initial_dq_rad_s"),
        },
        "action_summary": action_summary,
        "post_action_frame": frame,
        "shutdown_info": shutdown_info,
        "forced_exit_requested": should_force_exit,
        "live_episode_collected": False,
        "training_occurred": False,
        "persistent_volume_written": False,
        "verdicts": {
            "ISAAC_SIM_RUNTIME_READY": True,
            "FRANKA_SCENE_READY": scene_ok,
            "FRANKA_BACKEND_READY": scene_ok and ctrl_init_ok,
            "CONTROLLER_INITIALIZED": ctrl_init_ok,
            "CONTROLLER_ACTION_COMPUTED": action_computed_ok,
            "CONTROLLER_ACTION_VALIDATED": action_valid_ok,
            "CONTROLLER_ACTION_APPLIED": action_valid_ok and substeps_ok,
            "PHYSICS_SUBSTEPS_COMPLETED": substeps_ok,
            "POST_ACTION_TELEMETRY_VERIFIED": post_telem_ok,
            "CLEAN_SHUTDOWN_VERIFIED": shutdown_ok,
            "BOUNDED_SHUTDOWN_FORCED_EXIT": should_force_exit,
        },
    }

    if should_force_exit:
        print(json.dumps(result, indent=2), flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        exit_fn(0)
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 2.3O single-action controller smoke test.")
    parser.add_argument("--owner-approved", action="store_true")
    parser.add_argument("--eula-accepted", action="store_true")
    parser.add_argument("--allow-forced-exit", action="store_true")
    args = parser.parse_args(argv)

    res = run_controller_smoke_test(
        owner_approved=args.owner_approved,
        eula_accepted=args.eula_accepted,
        allow_forced_exit=args.allow_forced_exit,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0 if res["status"] == "QUALIFIED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
