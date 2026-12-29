"""Phase 2.3X — Dedicated one-action repaired-scene controller smoke test.

Verifies one single closed-loop ``compute_action()`` invocation of the pinned
Smoke-25 controller on the repaired Phase 2.3W Franka scene:
  1. Runtime & owner/EULA approval gates.
  2. Start repaired scene (idempotent PegHandFixedJoint + single-source hole geometry).
  3. Reset with probe1_initial_state_contract_v1.0 (EXPLICIT_HOME_ZERO_VEL, no episode_id).
  4. Validate scene integrity BEFORE controller invocation (fail closed).
  5. Invoke compute_action() EXACTLY ONCE, validate 7-DoF finite in-limit action.
  6. Execute EXACTLY 5 physics substeps @ 500 Hz.
  7. Capture post-action joint, torque, contact, hand/peg/tip telemetry.
  8. Re-validate scene integrity AFTER stepping (attachment, hole, peg-tip orientation).
  9. Bounded shutdown with honest graceful-vs-forced-exit classification.

Never creates an episode ID, writes a dataset, commits a volume, or trains a model.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Callable, Dict, Optional

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FRANKA_MAX_JOINT_VEL_RAD_S,
)
from probe1_3d.isaac_live_scene import PegHandAttachmentSpec, resolve_hole_geometry
from probe1_world_model.phase20_sim_runner import (
    EXPECTED_SUBSTEPS_PER_CONTROL,
    probe_simulator_runtime,
)
from probe1_world_model.phase21_episode_collector import IsaacLabFrankaBackend
from probe1_world_model.phase23r_initial_state import (
    INITIAL_STATE_CONTRACT_VERSION,
    InitialStateStrategy,
)
from probe1_world_model.phase23w_scene_integrity import validate_scene_integrity
from probe1_world_model.phase23w_scene_integrity_smoke_test import _read_hand_and_peg_pose

CANONICAL_SEED = 3402026
CANONICAL_HORIZON_STEPS = 400
CONTROLLER_COMMIT = "e6fe623991d75dbd87630bd0a3560fccd5a14315"
EXPECTED_SUBSTEPS = EXPECTED_SUBSTEPS_PER_CONTROL


def _validate_7dof_finite(vec: Any, name: str) -> tuple[bool, Optional[str]]:
    if not isinstance(vec, (list, tuple, np.ndarray)):
        return False, f"{name} missing or not a sequence."
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != 7:
        return False, f"{name} must have shape (7,), got {arr.shape}."
    if not bool(np.all(np.isfinite(arr))):
        return False, f"{name} contains non-finite values."
    return True, None


def run_one_action_repaired_smoke_test(
    *,
    owner_approved: bool = False,
    eula_accepted: bool = False,
    runtime_report: Optional[Dict[str, Any]] = None,
    backend: Optional[Any] = None,
    allow_forced_exit: bool = False,
    exit_fn: Callable[[int], Any] = os._exit,
) -> Dict[str, Any]:
    """Execute one fail-closed Phase 2.3X one-action repaired-scene smoke test."""
    rt = runtime_report if runtime_report is not None else probe_simulator_runtime()
    base: Dict[str, Any] = {
        "kind": "ONE_ACTION_REPAIRED_SMOKE_TEST",
        "controller_commit": CONTROLLER_COMMIT,
        "initial_state_contract_version": INITIAL_STATE_CONTRACT_VERSION,
        "initial_state_strategy": InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL.value,
        "PRE_ACTION_SCENE_INTEGRITY_VERIFIED": False,
        "CONTROLLER_ACTION_COMPUTED": False,
        "CONTROLLER_ACTION_VALIDATED": False,
        "PHYSICS_SUBSTEPS_COMPLETED": False,
        "SAFETY_LIMITS_VERIFIED": False,
        "POST_ACTION_SCENE_INTEGRITY_VERIFIED": False,
        "ONE_ACTION_REPAIRED_VERIFIED": False,
        "controller_invocation_count": 0,
        "physics_substeps_executed": 0,
        "controller_rejected": False,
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
    validation_errors: list[str] = []
    pre_validation: Optional[Dict[str, Any]] = None
    post_validation: Optional[Dict[str, Any]] = None
    pre_state: Optional[Dict[str, Any]] = None
    frame: Optional[Dict[str, Any]] = None
    controller_rejected = False
    controller_inv_count = 0
    substeps_executed = 0
    action_computed = False
    action_validated = False
    safety_ok = False
    shutdown_info: Dict[str, Any] = {"shutdown_ok": False, "shutdown_timed_out": False}

    try:
        startup_info = active_backend.start()
        reset_info = active_backend.reset_episode(
            {
                "seed": CANONICAL_SEED,
                "horizon_steps": CANONICAL_HORIZON_STEPS,
                "hole_offset_xy_m": [0.0, 0.0],
            }
        )
        spec = getattr(active_backend, "_scene_spec", None)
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
        init_res = reset_info.get("initial_state_result") or {}
        init_verified = bool(
            reset_info.get("reset_ok")
            and (
                bool(init_res.get("applied") and (init_res.get("validation") or {}).get("valid"))
                if init_res
                else False
            )
        )

        pre_pose = _read_hand_and_peg_pose(active_backend)
        pre_state = {
            "initial_q_rad": reset_info.get("initial_q_rad"),
            "initial_dq_rad_s": reset_info.get("initial_dq_rad_s"),
            "hole_mouth_xyz_m": list(hole_geom["hole_mouth_xyz_m"]) if hole_geom else [0.50, 0.0, 0.035],
            **pre_pose,
        }
        pre_validation = validate_scene_integrity(
            franka_scene_ready=bool(startup_info.get("scene_spec_present", True)),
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
        if not pre_validation["SCENE_INTEGRITY_VERIFIED"]:
            validation_errors.extend([f"pre_action: {e}" for e in pre_validation.get("errors", [])])
            raise RuntimeError(f"Pre-action scene integrity failed: {pre_validation['errors']}")

        # Invoke the real single controller action + 5 physics substeps.
        try:
            frame = active_backend.step_control(0, EXPECTED_SUBSTEPS)
        except Exception as ctrl_exc:
            controller_rejected = True
            raise RuntimeError(f"Controller/step_control failed: {type(ctrl_exc).__name__}: {ctrl_exc}") from ctrl_exc

        if not isinstance(frame, dict):
            raise RuntimeError("step_control() did not return a dict frame.")

        controller_inv_count = int(frame.get("controller_invocation_count", 0))
        substeps_executed = int(frame.get("simulation_step", 0))
        action_computed = controller_inv_count == 1
        if not action_computed:
            validation_errors.append(
                f"Expected controller_invocation_count == 1, got {controller_inv_count}."
            )

        q_tgt_ok, q_tgt_err = _validate_7dof_finite(frame.get("q_target_rad"), "q_target_rad")
        if not q_tgt_ok:
            validation_errors.append(q_tgt_err or "Invalid q_target_rad.")
        else:
            q_tgt_arr = np.asarray(frame["q_target_rad"], dtype=np.float64)
            in_limits = bool(
                np.all(q_tgt_arr >= FRANKA_JOINT_LOWER_RAD - 1e-4)
                and np.all(q_tgt_arr <= FRANKA_JOINT_UPPER_RAD + 1e-4)
            )
            if not in_limits:
                validation_errors.append("q_target_rad violates Franka joint position limits.")
            action_validated = bool(action_computed and q_tgt_ok and in_limits)

        q_post_ok, q_post_err = _validate_7dof_finite(frame.get("q_rad"), "q_rad")
        dq_post_ok, dq_post_err = _validate_7dof_finite(frame.get("dq_rad_s"), "dq_rad_s")
        if not q_post_ok:
            validation_errors.append(q_post_err or "Invalid post-action q_rad.")
        if not dq_post_ok:
            validation_errors.append(dq_post_err or "Invalid post-action dq_rad_s.")

        vel_within_limit = False
        if dq_post_ok:
            dq_arr = np.asarray(frame["dq_rad_s"], dtype=np.float64)
            vel_within_limit = bool(np.all(np.abs(dq_arr) <= FRANKA_MAX_JOINT_VEL_RAD_S))
            if not vel_within_limit:
                validation_errors.append("Post-action joint velocity exceeds FRANKA_MAX_JOINT_VEL_RAD_S.")

        torque_viol = bool(frame.get("torque_limit_violation", False))
        col_viol = bool(frame.get("collision_violation", False))
        if torque_viol:
            validation_errors.append("torque_limit_violation is True.")
        if col_viol:
            validation_errors.append("collision_violation is True.")
        safety_ok = bool(q_post_ok and dq_post_ok and vel_within_limit and not torque_viol and not col_viol)

        if substeps_executed != EXPECTED_SUBSTEPS:
            validation_errors.append(
                f"Expected physics_substeps_executed == {EXPECTED_SUBSTEPS}, got {substeps_executed}."
            )

        post_pose = _read_hand_and_peg_pose(active_backend)
        post_validation = validate_scene_integrity(
            franka_scene_ready=bool(startup_info.get("scene_spec_present", True)),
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
        if not post_validation["SCENE_INTEGRITY_VERIFIED"]:
            validation_errors.extend([f"post_action: {e}" for e in post_validation.get("errors", [])])
    except Exception as exc:
        failure_error = f"{type(exc).__name__}: {exc}"
    finally:
        shutdown_info = active_backend.shutdown()

    pre_ok = bool(pre_validation and pre_validation.get("SCENE_INTEGRITY_VERIFIED"))
    substeps_ok = bool(substeps_executed == EXPECTED_SUBSTEPS)
    post_ok = bool(post_validation and post_validation.get("SCENE_INTEGRITY_VERIFIED"))
    verified = bool(
        failure_error is None
        and len(validation_errors) == 0
        and pre_ok
        and action_computed
        and action_validated
        and substeps_ok
        and safety_ok
        and post_ok
    )
    shutdown_ok = bool(shutdown_info.get("shutdown_ok"))
    shutdown_timed_out = bool(shutdown_info.get("shutdown_timed_out"))
    should_force_exit = bool(allow_forced_exit and verified and shutdown_timed_out and not shutdown_ok)

    if verified and shutdown_ok:
        status = "ONE_ACTION_QUALIFIED"
        shutdown_mode = "GRACEFUL"
    elif should_force_exit:
        status = "ONE_ACTION_QUALIFIED_WITH_FORCED_EXIT"
        shutdown_mode = "FORCED_EXIT"
    else:
        status = "BLOCKED"
        shutdown_mode = "GRACEFUL" if shutdown_ok else "SHUTDOWN_INCOMPLETE"

    post_telemetry: Optional[Dict[str, Any]] = None
    if isinstance(frame, dict):
        post_telemetry = {
            "task_stage": frame.get("task_stage"),
            "operational_mode": frame.get("operational_mode"),
            "q_rad": frame.get("q_rad"),
            "dq_rad_s": frame.get("dq_rad_s"),
            "q_target_rad": frame.get("q_target_rad"),
            "applied_torque_nm": frame.get("applied_torque_nm"),
            "computed_torque_nm": frame.get("computed_torque_nm"),
            "contact_force_n": frame.get("contact_force_n"),
            "wrench_6d": frame.get("wrench_6d"),
            "peg_tip_position_m": frame.get("peg_tip_position_m"),
            "hole_relative_position_m": frame.get("hole_relative_position_m"),
            "torque_limit_violation": frame.get("torque_limit_violation"),
            "collision_violation": frame.get("collision_violation"),
            "availability": frame.get("availability"),
        }

    result: Dict[str, Any] = dict(
        base,
        status=status,
        failure_error=failure_error,
        validation_errors=validation_errors,
        controller_rejected=controller_rejected,
        PRE_ACTION_SCENE_INTEGRITY_VERIFIED=pre_ok,
        CONTROLLER_ACTION_COMPUTED=action_computed,
        CONTROLLER_ACTION_VALIDATED=action_validated,
        PHYSICS_SUBSTEPS_COMPLETED=substeps_ok,
        SAFETY_LIMITS_VERIFIED=safety_ok,
        POST_ACTION_SCENE_INTEGRITY_VERIFIED=post_ok,
        ONE_ACTION_REPAIRED_VERIFIED=verified,
        controller_invocation_count=controller_inv_count,
        physics_substeps_executed=substeps_executed,
        pre_action_state=pre_state,
        post_action_telemetry=post_telemetry,
        pre_action_validation=pre_validation,
        post_action_validation=post_validation,
        shutdown_info=shutdown_info,
        shutdown_mode=shutdown_mode,
    )
    if should_force_exit:
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        exit_fn(0)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2.3X one-action repaired-scene controller smoke test.")
    parser.add_argument("--owner-approved", action="store_true")
    parser.add_argument("--eula-accepted", action="store_true")
    parser.add_argument("--allow-forced-exit", action="store_true")
    args = parser.parse_args(argv)
    report = run_one_action_repaired_smoke_test(
        owner_approved=bool(args.owner_approved),
        eula_accepted=bool(args.eula_accepted),
        allow_forced_exit=bool(args.allow_forced_exit),
    )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0 if report.get("status") in (
        "ONE_ACTION_QUALIFIED",
        "ONE_ACTION_QUALIFIED_WITH_FORCED_EXIT",
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
