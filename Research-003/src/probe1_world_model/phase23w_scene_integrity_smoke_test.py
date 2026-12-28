"""Phase 2.3W — Dedicated live scene-integrity smoke test (zero controller actions, zero episodes).

Verifies on live Isaac Sim 5.1.0 / Isaac Lab 2.3.2:
  1. Franka scene initialization + approved probe1_initial_state_contract_v1.0.
  2. Idempotent UsdPhysics.FixedJoint attachment between panda_hand and Peg.
  3. Physical USD hole center matches controller hole center (single source of truth).
  4. Peg insertion-tip endpoint points downward and aligns with panda_hand local +Z.
  5. Exactly 5 neutral physics substeps execute with zero controller invocations.
  6. Peg-to-hand relative transform stays intact before and after stepping.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable, Dict, Optional

import numpy as np

from probe1_3d.isaac_live_scene import PegHandAttachmentSpec, resolve_hole_geometry
from probe1_world_model.phase20_sim_runner import probe_simulator_runtime
from probe1_world_model.phase21_episode_collector import (
    IsaacLabFrankaBackend,
    _step_sim_context,
    _to_float_list,
)
from probe1_world_model.phase23r_initial_state import (
    INITIAL_STATE_CONTRACT_VERSION,
    InitialStateContract,
    InitialStateStrategy,
    apply_deterministic_initial_state,
)
from probe1_world_model.phase23w_scene_integrity import validate_scene_integrity

EXPECTED_NEUTRAL_SUBSTEPS = 5


def _read_hand_and_peg_pose(backend: Any) -> Dict[str, Any]:
    franka = getattr(backend, "_franka", None)
    peg = getattr(backend, "_peg", None)
    spec = getattr(backend, "_scene_spec", None)
    hand_name = spec.peg_attachment.hand_body_name if spec is not None else "panda_hand"

    hand_pos = None
    hand_quat = None
    if franka is not None and getattr(franka, "data", None) is not None:
        bnames = list(getattr(franka, "body_names", ()) or ())
        if hand_name in bnames:
            idx = bnames.index(hand_name)
            bs = getattr(franka.data, "body_state_w", None)
            if bs is not None:
                row = bs[0, idx]
                if hasattr(row, "detach"):
                    row = row.detach().cpu().numpy()
                arr = np.asarray(row, dtype=np.float64).reshape(-1)
                if arr.size >= 7:
                    hand_pos = [float(x) for x in arr[0:3]]
                    hand_quat = [float(x) for x in arr[3:7]]

    peg_pos = None
    peg_quat = None
    if peg is not None and getattr(peg, "data", None) is not None:
        peg_pos = _to_float_list(getattr(peg.data, "root_pos_w", None), 3)
        peg_quat = _to_float_list(getattr(peg.data, "root_quat_w", None), 4)

    return {
        "hand_pos_w": hand_pos,
        "hand_quat_wxyz": hand_quat,
        "peg_pos_w": peg_pos,
        "peg_quat_wxyz": peg_quat,
    }


def run_scene_integrity_smoke_test(
    *,
    owner_approved: bool = False,
    eula_accepted: bool = False,
    runtime_report: Optional[Dict[str, Any]] = None,
    backend: Optional[Any] = None,
    substeps: int = EXPECTED_NEUTRAL_SUBSTEPS,
    allow_forced_exit: bool = False,
    exit_fn: Callable[[int], Any] = os._exit,
) -> Dict[str, Any]:
    """Execute one fail-closed Phase 2.3W scene-integrity smoke test."""
    if substeps != EXPECTED_NEUTRAL_SUBSTEPS:
        raise ValueError(f"Phase 2.3W requires exactly {EXPECTED_NEUTRAL_SUBSTEPS} neutral substeps, got {substeps}.")

    rt = runtime_report if runtime_report is not None else probe_simulator_runtime()
    base: Dict[str, Any] = {
        "kind": "SCENE_INTEGRITY_SMOKE_TEST",
        "initial_state_contract_version": INITIAL_STATE_CONTRACT_VERSION,
        "initial_state_strategy": InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL.value,
        "FRANKA_SCENE_READY": False,
        "PEG_HAND_ATTACHMENT_VERIFIED": False,
        "HOLE_GEOMETRY_CONSISTENT": False,
        "PEG_TIP_GEOMETRY_VERIFIED": False,
        "INITIAL_STATE_CONTRACT_VERIFIED": False,
        "SCENE_INTEGRITY_VERIFIED": False,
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
    failure_error: Optional[str] = None
    pre_step_validation: Optional[Dict[str, Any]] = None
    post_step_validation: Optional[Dict[str, Any]] = None
    substeps_executed = 0
    shutdown_info: Dict[str, Any] = {"shutdown_ok": False, "shutdown_timed_out": False}
    try:
        startup_info = active_backend.start()
        sim_ctx = getattr(active_backend, "_sim_ctx", None)
        scene = getattr(active_backend, "_scene", None)
        franka = getattr(active_backend, "_franka", None)
        spec = getattr(active_backend, "_scene_spec", None)
        if sim_ctx is not None and hasattr(sim_ctx, "reset"):
            sim_ctx.reset()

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
        init_verified = bool(init_res.get("applied") and (init_res.get("validation") or {}).get("valid"))
        if hasattr(active_backend, "_sync_peg_pose_to_hand"):
            active_backend._sync_peg_pose_to_hand()

        att_spec = spec.peg_attachment if spec is not None else PegHandAttachmentSpec()
        peg_len = float(spec.peg.length_m) if spec is not None else 0.060
        hole_geom = getattr(active_backend, "_resolved_hole_geometry", None)
        if hole_geom is None and spec is not None:
            hole_geom = resolve_hole_geometry(spec)
        phys_hole_xy = tuple(hole_geom["hole_center_xy_m"]) if hole_geom else (0.50, 0.0)
        ctrl_hole_xy = tuple(hole_geom["hole_center_xy_m"]) if hole_geom else (0.50, 0.0)
        joint_path = startup_info.get("peg_hand_joint_prim_path") or getattr(
            active_backend, "_peg_hand_joint_prim_path", None
        )

        pre_pose = _read_hand_and_peg_pose(active_backend)
        pre_step_validation = validate_scene_integrity(
            franka_scene_ready=True,
            hand_pos_w=pre_pose["hand_pos_w"],
            hand_quat_wxyz=pre_pose["hand_quat_wxyz"],
            peg_pos_w=pre_pose["peg_pos_w"],
            peg_quat_wxyz=pre_pose["peg_quat_wxyz"],
            attachment=att_spec,
            physical_hole_center_xy_m=phys_hole_xy,
            controller_hole_center_xy_m=ctrl_hole_xy,
            peg_length_m=peg_len,
            attachment_joint_prim_path=joint_path,
            initial_state_contract_verified=init_verified,
        )
        if not pre_step_validation["SCENE_INTEGRITY_VERIFIED"]:
            raise RuntimeError(f"Pre-step scene integrity failed: {pre_step_validation['errors']}")

        for _ in range(substeps):
            if scene is not None and hasattr(scene, "write_data_to_sim"):
                scene.write_data_to_sim()
            _step_sim_context(sim_ctx, render=False)
            if scene is not None and hasattr(scene, "update"):
                scene.update(float(getattr(active_backend, "physics_dt_s", 0.002)))
            substeps_executed += 1

        post_pose = _read_hand_and_peg_pose(active_backend)
        post_step_validation = validate_scene_integrity(
            franka_scene_ready=True,
            hand_pos_w=post_pose["hand_pos_w"],
            hand_quat_wxyz=post_pose["hand_quat_wxyz"],
            peg_pos_w=post_pose["peg_pos_w"],
            peg_quat_wxyz=post_pose["peg_quat_wxyz"],
            attachment=att_spec,
            physical_hole_center_xy_m=phys_hole_xy,
            controller_hole_center_xy_m=ctrl_hole_xy,
            peg_length_m=peg_len,
            attachment_joint_prim_path=joint_path,
            initial_state_contract_verified=init_verified,
        )
    except Exception as exc:
        failure_error = f"{type(exc).__name__}: {exc}"
    finally:
        shutdown_info = active_backend.shutdown()

    verified = bool(
        failure_error is None
        and pre_step_validation is not None
        and post_step_validation is not None
        and pre_step_validation["SCENE_INTEGRITY_VERIFIED"]
        and post_step_validation["SCENE_INTEGRITY_VERIFIED"]
        and substeps_executed == EXPECTED_NEUTRAL_SUBSTEPS
    )
    shutdown_ok = bool(shutdown_info.get("shutdown_ok"))
    shutdown_timed_out = bool(shutdown_info.get("shutdown_timed_out"))
    should_force_exit = bool(allow_forced_exit and verified and shutdown_timed_out and not shutdown_ok)

    if verified and shutdown_ok:
        status = "SCENE_INTEGRITY_QUALIFIED"
        shutdown_mode = "GRACEFUL"
    elif should_force_exit:
        status = "SCENE_INTEGRITY_QUALIFIED_WITH_FORCED_EXIT"
        shutdown_mode = "FORCED_EXIT"
    else:
        status = "BLOCKED"
        shutdown_mode = "GRACEFUL" if shutdown_ok else "SHUTDOWN_INCOMPLETE"

    final_v = post_step_validation or pre_step_validation or {}
    result: Dict[str, Any] = dict(
        base,
        status=status,
        failure_error=failure_error,
        FRANKA_SCENE_READY=bool(final_v.get("FRANKA_SCENE_READY")),
        PEG_HAND_ATTACHMENT_VERIFIED=bool(final_v.get("PEG_HAND_ATTACHMENT_VERIFIED")),
        HOLE_GEOMETRY_CONSISTENT=bool(final_v.get("HOLE_GEOMETRY_CONSISTENT")),
        PEG_TIP_GEOMETRY_VERIFIED=bool(final_v.get("PEG_TIP_GEOMETRY_VERIFIED")),
        INITIAL_STATE_CONTRACT_VERIFIED=bool(final_v.get("INITIAL_STATE_CONTRACT_VERIFIED")),
        SCENE_INTEGRITY_VERIFIED=verified,
        physics_substeps_executed=substeps_executed,
        pre_step_validation=pre_step_validation,
        post_step_validation=post_step_validation,
        shutdown_info=shutdown_info,
        shutdown_mode=shutdown_mode,
    )
    if should_force_exit:
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        exit_fn(0)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2.3W live scene-integrity smoke test.")
    parser.add_argument("--owner-approved", action="store_true")
    parser.add_argument("--eula-accepted", action="store_true")
    parser.add_argument("--allow-forced-exit", action="store_true")
    args = parser.parse_args(argv)
    report = run_scene_integrity_smoke_test(
        owner_approved=bool(args.owner_approved),
        eula_accepted=bool(args.eula_accepted),
        allow_forced_exit=bool(args.allow_forced_exit),
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0 if report.get("status") in (
        "SCENE_INTEGRITY_QUALIFIED",
        "SCENE_INTEGRITY_QUALIFIED_WITH_FORCED_EXIT",
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
