"""Phase 2.3 — First Live Isaac Sim Qualification runner (non-episode physics smoke test).

Designed to run inside the pinned Modal L40S Ubuntu 22.04 container
(``Research-003/docker/Dockerfile.isaaclab23``) ONLY after explicit owner approval
and NVIDIA EULA acceptance.

Strictly fail-closed:
  - Never provisions cloud resources.
  - Never collects ``p16_nominal_approach_00`` or runs HCTT training.
  - Guarantees clean simulator shutdown in ``finally``.
  - Never marks any live gate ready without actual runtime evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from probe1_world_model.phase20_sim_runner import (
    EXPECTED_SUBSTEPS_PER_CONTROL,
    probe_simulator_runtime,
)
from probe1_world_model.phase21_episode_collector import (
    IsaacLabFrankaBackend,
    SimulatorBackendProtocol,
)

DEFAULT_SMOKE_CONTROL_STEPS = 5  # 25 physics substeps @ 500 Hz (NOT a research episode)


def run_live_qualification(
    *,
    owner_approved: bool = False,
    eula_accepted: bool = False,
    smoke_control_steps: int = DEFAULT_SMOKE_CONTROL_STEPS,
    runtime_report: Optional[Dict[str, Any]] = None,
    backend: Optional[Any] = None,
    output_dir: Optional[Path] = None,
    allow_forced_exit: bool = False,
    exit_fn: Callable[[int], Any] = os._exit,
) -> Dict[str, Any]:
    """Execute the neutral, physics-only Phase 2.3A live simulator qualification.

    Never invokes ``FrankaPegInHoleController.compute_step()``, never generates an
    episode ID, dataset record, or training artifact. When ``output_dir`` is omitted,
    returns JSON evidence strictly inline (zero persistent volume writes).
    """
    if smoke_control_steps != DEFAULT_SMOKE_CONTROL_STEPS:
        if smoke_control_steps <= 0 or smoke_control_steps > 20:
            raise ValueError(f"smoke_control_steps must be in [1, 20], got {smoke_control_steps}.")

    rt = runtime_report if runtime_report is not None else probe_simulator_runtime()
    if not owner_approved or not eula_accepted:
        return {
            "status": "OWNER_APPROVAL_REQUIRED",
            "owner_approved": bool(owner_approved),
            "eula_accepted": bool(eula_accepted),
            "runtime_verdict": rt.get("runtime_verdict"),
            "task_controller_invoked": False,
            "live_episode_collected": False,
            "training_occurred": False,
            "verdicts": {
                "MODAL_RESOURCE_PROVISIONED": False,
                "ISAAC_SIM_RUNTIME_READY": False,
                "FRANKA_SCENE_READY": False,
                "FRANKA_BACKEND_READY": False,
                "PHYSICS_SMOKE_TEST_READY": False,
                "TELEMETRY_LIVE_VERIFIED": False,
                "CLEAN_SHUTDOWN_VERIFIED": False,
            },
        }

    if rt.get("runtime_verdict") != "SIMULATOR_RUNTIME_READY":
        return {
            "status": "BLOCKED",
            "reason": f"Runtime not ready: {rt.get('runtime_verdict')}",
            "blockers": rt.get("blockers", []),
            "task_controller_invoked": False,
            "live_episode_collected": False,
            "training_occurred": False,
            "verdicts": {
                "MODAL_RESOURCE_PROVISIONED": False,
                "ISAAC_SIM_RUNTIME_READY": False,
                "FRANKA_SCENE_READY": False,
                "FRANKA_BACKEND_READY": False,
                "PHYSICS_SMOKE_TEST_READY": False,
                "TELEMETRY_LIVE_VERIFIED": False,
                "CLEAN_SHUTDOWN_VERIFIED": False,
            },
        }

    active_backend = backend if backend is not None else IsaacLabFrankaBackend(headless=True)
    if hasattr(active_backend, "run_neutral_physics_qualification"):
        qual = active_backend.run_neutral_physics_qualification(
            control_intervals=smoke_control_steps,
            substeps_per_interval=EXPECTED_SUBSTEPS_PER_CONTROL,
        )
        startup_info = qual.get("startup_info", {})
        smoke_frames = qual.get("frames", [])
        shutdown_info = qual.get("shutdown_info", {"shutdown_ok": False})
        reset_info: Dict[str, Any] = {
            "initial_q_rad": qual.get("initial_q_rad"),
            "initial_dq_rad_s": qual.get("initial_dq_rad_s"),
        }
        task_controller_invoked = bool(qual.get("task_controller_invoked", False))
    else:
        smoke_frames = []
        startup_info = {}
        reset_info = {}
        shutdown_info = {"shutdown_ok": False}
        task_controller_invoked = False
        try:
            startup_info = active_backend.start()
            reset_info = active_backend.reset_episode(
                {"seed": 0, "kind": "NEUTRAL_PHYSICS_ONLY_QUALIFICATION"}
            )
            for step_idx in range(smoke_control_steps):
                smoke_frames.append(
                    active_backend.step_control(step_idx, EXPECTED_SUBSTEPS_PER_CONTROL)
                )
        finally:
            shutdown_info = active_backend.shutdown()

    scene_ok = bool(startup_info.get("scene_spec_present") and len(startup_info.get("joint_names", [])) >= 7)
    physics_ok = len(smoke_frames) == smoke_control_steps
    shutdown_ok = bool(shutdown_info.get("shutdown_ok"))
    shutdown_timed_out = bool(shutdown_info.get("shutdown_timed_out"))
    telemetry_ok = physics_ok and all(
        isinstance(f.get("q_rad"), list) and len(f["q_rad"]) == 7
        and isinstance(f.get("dq_rad_s"), list) and len(f["dq_rad_s"]) == 7
        for f in smoke_frames
    )
    core_ok = scene_ok and physics_ok and telemetry_ok and (not task_controller_invoked)
    should_force_exit = bool(allow_forced_exit and core_ok and shutdown_timed_out and not shutdown_ok)

    if core_ok and shutdown_ok:
        status = "QUALIFIED"
    elif should_force_exit:
        status = "PHYSICS_QUALIFIED_WITH_FORCED_EXIT"
    else:
        status = "BLOCKED"

    result: Dict[str, Any] = {
        "status": status,
        "kind": "NEUTRAL_PHYSICS_ONLY_QUALIFICATION",
        "task_controller_invoked": task_controller_invoked,
        "smoke_control_steps": smoke_control_steps,
        "physics_substeps_executed": smoke_control_steps * EXPECTED_SUBSTEPS_PER_CONTROL,
        "runtime": rt,
        "startup_info": startup_info,
        "reset_info": reset_info,
        "smoke_frames": smoke_frames,
        "shutdown_info": shutdown_info,
        "live_episode_collected": False,
        "training_occurred": False,
        "persistent_volume_written": output_dir is not None,
        "forced_exit_requested": should_force_exit,
        "verdicts": {
            "ISAAC_SIM_RUNTIME_READY": True,
            "FRANKA_SCENE_READY": scene_ok,
            "FRANKA_BACKEND_READY": scene_ok and physics_ok,
            "PHYSICS_SMOKE_TEST_READY": physics_ok,
            "TELEMETRY_LIVE_VERIFIED": telemetry_ok,
            "CLEAN_SHUTDOWN_VERIFIED": shutdown_ok,
            "BOUNDED_SHUTDOWN_FORCED_EXIT": should_force_exit,
        },
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "modal_runtime.json").write_text(json.dumps(rt, indent=2), encoding="utf-8")
        (output_dir / "simulator_startup.json").write_text(
            json.dumps({"startup_info": startup_info, "shutdown_info": shutdown_info}, indent=2),
            encoding="utf-8",
        )
        (output_dir / "franka_scene_runtime.json").write_text(
            json.dumps(
                {
                    "joint_names": startup_info.get("joint_names"),
                    "contact_sensor_bound": startup_info.get("contact_sensor_bound"),
                    "reset_info": reset_info,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (output_dir / "actuator_telemetry.json").write_text(
            json.dumps(
                {
                    "actuator_config_snapshot": startup_info.get("actuator_config_snapshot"),
                    "smoke_frames": smoke_frames,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if should_force_exit:
        # Flush complete report BEFORE subprocess forced termination (never call in Modal parent!).
        print(json.dumps(result, indent=2), flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        exit_fn(0)
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 2.3 live Isaac Sim qualification.")
    parser.add_argument("--owner-approved", action="store_true", help="Explicit owner approval for paid Modal run.")
    parser.add_argument("--eula-accepted", action="store_true", help="Explicit NVIDIA Isaac Sim EULA acceptance.")
    parser.add_argument("--smoke-steps", type=int, default=DEFAULT_SMOKE_CONTROL_STEPS)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--allow-forced-exit",
        action="store_true",
        help="Opt-in subprocess-only os._exit(0) after flushing complete report if bounded close() hangs on gVisor.",
    )
    args = parser.parse_args(argv)

    res = run_live_qualification(
        owner_approved=args.owner_approved,
        eula_accepted=args.eula_accepted,
        smoke_control_steps=args.smoke_steps,
        output_dir=args.output_dir,
        allow_forced_exit=args.allow_forced_exit,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0 if res["status"] == "QUALIFIED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
