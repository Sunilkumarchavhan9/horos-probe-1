"""Phase 2.3P — Dedicated single-episode collector for ``p16_nominal_approach_00``.

Collects exactly one canonical diagnostic episode (400 control steps, 2,000 physics
substeps, 100 Hz control, 500 Hz physics, 20 Hz observations / 80 frames) using the
pinned Smoke-25 controller (``compute_action()`` only; no ``_last_q_target`` fallback).

This module enforces:
- Independent execution gate (``EXECUTION_AUTHORIZED`` / ``owner_authorized``).
- Independent remote persistence gate (``approve_remote_artifact_write``).
- ``TRAINING_PERMITTED = 0`` always.
- Real ``FRANKA_PANDA_CFG`` actuator limit margins without invented tolerances.
- Fail-closed abort statuses (never marks an incomplete trajectory as complete).
- Atomic flush/fsync/SHA-256/readback persistence via ``phase23m_single_episode_gate``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
)
from probe1_world_model.phase20_sim_runner import (
    DEFAULT_PILOT_MANIFEST_PATH,
    EXPECTED_CONTROL_STEPS,
    EXPECTED_OBS_FRAMES,
    EXPECTED_SUBSTEPS_PER_CONTROL,
    TARGET_EPISODE_ID,
    validate_first_episode_payload,
)
from probe1_world_model.phase21_episode_collector import (
    ALLOWED_CONTROLLER_VERSIONS,
    CONTROLLER_VERSION_V1,
    IsaacLabFrankaBackend,
    compute_canonical_payload_sha256,
    resolve_controller_provenance,
)
from probe1_world_model.phase23m_single_episode_gate import (
    CANONICAL_MANIFEST_SHA256,
    SingleEpisodeGateConfig,
    evaluate_single_episode_authorization,
    write_and_verify_episode_atomically,
)

CONTROLLER_COMMIT = "e6fe623991d75dbd87630bd0a3560fccd5a14315"
EXPECTED_PHYSICS_SUBSTEPS = EXPECTED_CONTROL_STEPS * EXPECTED_SUBSTEPS_PER_CONTROL  # 2000

# Directly observed live FRANKA_PANDA_CFG limits from Phase 2.3I/2.3J/2.3L/2.3O (Modal L40S).
FRANKA_ARM_EFFORT_LIMITS_NM: Tuple[float, ...] = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
FRANKA_ARM_VELOCITY_LIMITS_RAD_S: Tuple[float, ...] = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)

EXACT_OBS_STEP_INDICES: List[int] = [
    (k + 1) * EXPECTED_SUBSTEPS_PER_CONTROL - 1 for k in range(EXPECTED_OBS_FRAMES)
]


def compute_actuator_limit_telemetry(
    *,
    q_rad: List[float],
    dq_rad_s: List[float],
    applied_torque_nm: Optional[List[float]],
    computed_torque_nm: Optional[List[float]],
    effort_limits_nm: Tuple[float, ...] = FRANKA_ARM_EFFORT_LIMITS_NM,
    velocity_limits_rad_s: Tuple[float, ...] = FRANKA_ARM_VELOCITY_LIMITS_RAD_S,
) -> Dict[str, Any]:
    """Compute exact hardware limit margins & saturation flags with zero invented thresholds."""
    if len(q_rad) != 7 or len(dq_rad_s) != 7:
        raise ValueError("q_rad and dq_rad_s must each have length 7.")

    vel_margin = [
        round(float(velocity_limits_rad_s[i] - abs(float(dq_rad_s[i]))), 6) for i in range(7)
    ]
    vel_proximity = [
        round(float(abs(float(dq_rad_s[i])) / velocity_limits_rad_s[i]), 6) for i in range(7)
    ]
    vel_at_or_above = [bool(abs(float(dq_rad_s[i])) >= velocity_limits_rad_s[i]) for i in range(7)]

    joint_pos_margin = [
        round(
            float(
                min(
                    float(q_rad[i]) - float(FRANKA_JOINT_LOWER_RAD[i]),
                    float(FRANKA_JOINT_UPPER_RAD[i]) - float(q_rad[i]),
                )
            ),
            6,
        )
        for i in range(7)
    ]

    if applied_torque_nm is not None and len(applied_torque_nm) == 7:
        applied_margin: Optional[List[float]] = [
            round(float(effort_limits_nm[i] - abs(float(applied_torque_nm[i]))), 6) for i in range(7)
        ]
        applied_at_limit: Optional[List[bool]] = [
            bool(abs(float(applied_torque_nm[i])) >= effort_limits_nm[i]) for i in range(7)
        ]
        applied_exceeds_limit = bool(
            any(abs(float(applied_torque_nm[i])) > effort_limits_nm[i] for i in range(7))
        )
        torque_saturated = bool(any(applied_at_limit))
    else:
        applied_margin = None
        applied_at_limit = None
        applied_exceeds_limit = False
        torque_saturated = False

    if computed_torque_nm is not None and len(computed_torque_nm) == 7:
        computed_exceeds_limit: Optional[List[bool]] = [
            bool(abs(float(computed_torque_nm[i])) > effort_limits_nm[i]) for i in range(7)
        ]
    else:
        computed_exceeds_limit = None

    return {
        "effort_limits_nm": list(effort_limits_nm),
        "velocity_limits_rad_s": list(velocity_limits_rad_s),
        "torque_saturation": torque_saturated,
        "applied_torque_at_limit": applied_at_limit,
        "computed_torque_exceeds_limit": computed_exceeds_limit,
        "applied_torque_margin_nm": applied_margin,
        "applied_torque_exceeds_limit": applied_exceeds_limit,
        "velocity_limit_margin_rad_s": vel_margin,
        "velocity_limit_proximity_ratio": vel_proximity,
        "velocity_at_or_above_limit": vel_at_or_above,
        "joint_position_margin_rad": joint_pos_margin,
    }


def _enrich_and_validate_frame(
    frame: Dict[str, Any],
    step_idx: int,
    *,
    enforce_velocity_limit_abort: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate mandatory frame fields and attach real FRANKA_PANDA_CFG limit telemetry."""
    if not isinstance(frame, dict):
        return None, "ABORTED_INVALID_OBSERVATION"
    q_rad = frame.get("q_rad")
    dq_rad_s = frame.get("dq_rad_s")
    q_tgt = frame.get("q_target_rad")
    for name, vec in (("q_rad", q_rad), ("dq_rad_s", dq_rad_s), ("q_target_rad", q_tgt)):
        if not isinstance(vec, list) or len(vec) != 7:
            return None, "ABORTED_INVALID_OBSERVATION"
        if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vec):
            return None, "ABORTED_INVALID_OBSERVATION"

    # Check actual Franka joint position limits (zero invented margin).
    q_arr = np.asarray(q_rad, dtype=np.float64)
    if not bool(np.all(q_arr >= FRANKA_JOINT_LOWER_RAD) and np.all(q_arr <= FRANKA_JOINT_UPPER_RAD)):
        return None, "ABORTED_JOINT_LIMIT_VIOLATION"

    if frame.get("collision_violation") is True:
        return None, "ABORTED_COLLISION"

    applied_trq = frame.get("applied_torque_nm")
    computed_trq = frame.get("computed_torque_nm")
    limit_telem = compute_actuator_limit_telemetry(
        q_rad=q_rad,
        dq_rad_s=dq_rad_s,
        applied_torque_nm=applied_trq,
        computed_torque_nm=computed_trq,
    )

    enriched = dict(frame)
    enriched["control_step_idx"] = int(step_idx)
    enriched["actuator_limits_telemetry"] = limit_telem
    enriched["torque_limit_violation"] = bool(limit_telem["applied_torque_exceeds_limit"])
    enriched["torque_saturation"] = bool(limit_telem["torque_saturation"])
    enriched["velocity_limit_violation"] = bool(any(limit_telem["velocity_at_or_above_limit"]))
    if enriched["torque_limit_violation"]:
        return enriched, "ABORTED_TORQUE_LIMIT_VIOLATION"
    if enforce_velocity_limit_abort and enriched["velocity_limit_violation"]:
        return enriched, "ABORTED_VELOCITY_LIMIT_VIOLATION"
    return enriched, None


from probe1_3d.isaac_live_scene import PegHandAttachmentSpec, resolve_hole_geometry
from probe1_world_model.phase23w_scene_integrity import validate_scene_integrity
from probe1_world_model.phase23w_scene_integrity_smoke_test import _read_hand_and_peg_pose


def _run_stage_scene_integrity_check(
    backend: Any,
    *,
    startup_info: Dict[str, Any],
    reset_info: Optional[Dict[str, Any]] = None,
    require_validation: bool = False,
) -> Optional[Dict[str, Any]]:
    """Run canonical validate_scene_integrity() when live hand/peg poses exist (or when required)."""
    pose = _read_hand_and_peg_pose(backend)
    has_poses = all(pose.get(k) is not None for k in ("hand_pos_w", "hand_quat_wxyz", "peg_pos_w", "peg_quat_wxyz"))
    if not has_poses and not require_validation:
        return None
    spec = getattr(backend, "_scene_spec", None)
    att_spec = spec.peg_attachment if spec is not None else PegHandAttachmentSpec()
    peg_len = float(spec.peg.length_m) if spec is not None else 0.060
    hole_geom = getattr(backend, "_resolved_hole_geometry", None)
    if hole_geom is None and spec is not None:
        hole_geom = resolve_hole_geometry(spec)
    phys_hole_xy = tuple(hole_geom["hole_center_xy_m"]) if hole_geom else (0.50, 0.0)
    ctrl_hole_xy = tuple(hole_geom["hole_center_xy_m"]) if hole_geom else (0.50, 0.0)
    joint_path = startup_info.get("peg_hand_joint_prim_path") or getattr(backend, "_peg_hand_joint_prim_path", None)
    init_verified = True
    if reset_info is not None:
        init_res = reset_info.get("initial_state_result") or {}
        if init_res:
            init_verified = bool(init_res.get("applied") and (init_res.get("validation") or {}).get("valid"))
        else:
            init_verified = bool(reset_info.get("reset_ok", False))
    return validate_scene_integrity(
        franka_scene_ready=bool(startup_info.get("scene_spec_present", True)),
        hand_pos_w=pose["hand_pos_w"],
        hand_quat_wxyz=pose["hand_quat_wxyz"],
        peg_pos_w=pose["peg_pos_w"],
        peg_quat_wxyz=pose["peg_quat_wxyz"],
        attachment=att_spec,
        physical_hole_center_xy_m=phys_hole_xy,
        controller_hole_center_xy_m=ctrl_hole_xy,
        peg_length_m=peg_len,
        attachment_joint_prim_path=joint_path,
        initial_state_contract_verified=init_verified,
    )


ARM_B_MANIFEST_SCHEMA = "probe1_phase23ac_ab_manifest_v1.0"
DEFAULT_ARM_B_MANIFEST_PATH = (
    Path(__file__).resolve().parents[2] / "reports" / "phase2_3" / "phase23ac_arm_b_manifest.json"
)
ARM_B_MANIFEST_SHA256 = "254766cdcff8668d02f0a45b3f34f7a7385fd7021702db6b5d768efd75907ca1"


DEFAULT_DIAGNOSTIC_MAX_CONTROL_STEPS = 200


def load_and_verify_arm_b_manifest(
    manifest_path: Path,
    *,
    expected_sha256: Optional[str] = None,
    episode_id: str,
    controller_version: str,
    allow_diagnostic_controller_override: bool = False,
) -> Dict[str, Any]:
    """Load and strictly verify the isolated versioned Arm B experiment manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Arm B manifest not found: {manifest_path}")
    raw_bytes = manifest_path.read_bytes()
    # Normalize CRLF -> LF so manifest SHA-256 is invariant under .gitattributes eol=crlf checkouts.
    actual_sha = hashlib.sha256(raw_bytes.replace(b"\r\n", b"\n")).hexdigest()
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"Arm B manifest SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}."
        )
    doc = json.loads(raw_bytes.decode("utf-8"))
    if doc.get("schema_version") != ARM_B_MANIFEST_SCHEMA:
        raise ValueError(f"Unexpected Arm B manifest schema_version: {doc.get('schema_version')!r}.")
    if doc.get("frozen_canonical_manifest_modified") is not False:
        raise ValueError("Arm B manifest must attest frozen_canonical_manifest_modified=False.")
    ep = doc.get("arm_b_episode")
    if not isinstance(ep, dict):
        raise ValueError("Arm B manifest missing 'arm_b_episode' object.")
    if ep.get("episode_id") != episode_id:
        raise ValueError(
            f"Arm B manifest episode mismatch: manifest={ep.get('episode_id')!r}, requested={episode_id!r}."
        )
    manifest_ctrl_ver = ep.get("controller_version")
    diagnostic_override_from: Optional[str] = None
    prov = resolve_controller_provenance(controller_version)
    if manifest_ctrl_ver != controller_version:
        if not (allow_diagnostic_controller_override and controller_version == "probe1_controller_v2_1"):
            raise ValueError(
                f"Arm B manifest controller_version mismatch: manifest={manifest_ctrl_ver!r}, "
                f"requested={controller_version!r}."
            )
        diagnostic_override_from = str(manifest_ctrl_ver)
    else:
        if ep.get("controller_commit") != prov["controller_commit"]:
            raise ValueError(
                f"Arm B controller_commit mismatch: manifest={ep.get('controller_commit')!r}, "
                f"actual={prov['controller_commit']!r}."
            )
        if ep.get("controller_implementation_sha256") != prov["controller_implementation_sha256"]:
            raise ValueError(
                f"Arm B controller_implementation_sha256 mismatch: "
                f"manifest={ep.get('controller_implementation_sha256')!r}, "
                f"actual={prov['controller_implementation_sha256']!r}."
            )
    if int(ep.get("horizon_steps", -1)) != EXPECTED_CONTROL_STEPS:
        raise ValueError(f"Expected horizon_steps={EXPECTED_CONTROL_STEPS}, got {ep.get('horizon_steps')!r}.")
    if float(ep.get("peg_mass_kg", -1.0)) <= 0.0:
        raise ValueError(f"Invalid peg_mass_kg: {ep.get('peg_mass_kg')!r}.")
    s_mu = float(ep.get("static_friction", -1.0))
    d_mu = float(ep.get("dynamic_friction", -1.0))
    if not (0.0 <= d_mu <= s_mu):
        raise ValueError(f"Invalid friction values: static={s_mu}, dynamic={d_mu}.")
    return {
        "episode_spec": dict(ep),
        "manifest_sha256": actual_sha,
        "manifest_path": str(manifest_path),
        "controller_provenance": prov,
        "baseline_provenance": doc.get("baseline_provenance"),
        "diagnostic_controller_override_from": diagnostic_override_from,
    }


def run_single_diagnostic_episode(
    *,
    episode_id: str = TARGET_EPISODE_ID,
    manifest_path: Path = DEFAULT_PILOT_MANIFEST_PATH,
    expected_manifest_sha256: str = CANONICAL_MANIFEST_SHA256,
    owner_authorized: bool = False,
    execution_authorized: int = 0,
    approve_remote_artifact_write: bool = False,
    training_permitted: int = 0,
    output_path: Optional[Path] = None,
    backend: Optional[Any] = None,
    allow_forced_exit: bool = False,
    enforce_velocity_limit_abort: bool = True,
    require_zero_initial_velocity: bool = False,
    require_scene_integrity_validation: bool = False,
    controller_version: str = CONTROLLER_VERSION_V1,
    arm_b_manifest_path: Optional[Path] = None,
    expected_arm_b_manifest_sha256: Optional[str] = None,
    diagnostic_mode: bool = False,
    max_control_steps: Optional[int] = None,
    diagnostic_payload_out: Optional[Path] = None,
    exit_fn: Callable[[int], Any] = os._exit,
) -> Dict[str, Any]:
    """Execute exactly one canonical Franka diagnostic episode with fail-closed gates."""
    if controller_version not in ALLOWED_CONTROLLER_VERSIONS:
        raise ValueError(
            f"Unsupported controller_version {controller_version!r}; allowed: {ALLOWED_CONTROLLER_VERSIONS!r}."
        )
    ctrl_prov = resolve_controller_provenance(controller_version)
    if not isinstance(episode_id, str) or not episode_id.strip():
        raise ValueError("episode_id must be a non-empty canonical manifest episode ID.")
    if training_permitted != 0:
        raise PermissionError("TRAINING_PERMITTED must remain 0 in Phase 2.3P.")
    if diagnostic_mode and approve_remote_artifact_write:
        raise PermissionError("diagnostic_mode forbids remote artifact persistence (approve_remote_artifact_write must be False).")
    if diagnostic_mode:
        effective_max_steps = int(max_control_steps) if max_control_steps is not None else DEFAULT_DIAGNOSTIC_MAX_CONTROL_STEPS
        if not (1 <= effective_max_steps <= EXPECTED_CONTROL_STEPS):
            raise ValueError(
                f"max_control_steps must be in [1, {EXPECTED_CONTROL_STEPS}] for diagnostic_mode, got {effective_max_steps}."
            )
    elif max_control_steps is not None:
        raise ValueError("max_control_steps override is only permitted when diagnostic_mode=True.")
    else:
        effective_max_steps = EXPECTED_CONTROL_STEPS
    if approve_remote_artifact_write and output_path is not None and output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing episode artifact: {output_path}")

    diagnostic_override_from: Optional[str] = None
    if arm_b_manifest_path is not None:
        verified_arm_b = load_and_verify_arm_b_manifest(
            Path(arm_b_manifest_path),
            expected_sha256=expected_arm_b_manifest_sha256,
            episode_id=episode_id,
            controller_version=controller_version,
            allow_diagnostic_controller_override=bool(diagnostic_mode),
        )
        diagnostic_override_from = verified_arm_b.get("diagnostic_controller_override_from")
        if not owner_authorized or int(execution_authorized) != 1:
            return {
                "status": "EXECUTION_NOT_AUTHORIZED",
                "episode_id": episode_id,
                "controller_version": controller_version,
                "manifest_integrity": {
                    "verified": True,
                    "configured_sha256": verified_arm_b["manifest_sha256"],
                    "source": "arm_b_experiment_manifest",
                },
                "completed_control_steps": 0,
                "physics_substeps_executed": 0,
                "observation_frame_count": 0,
                "persisted": False,
                "training_occurred": False,
                "approve_remote_artifact_write": bool(approve_remote_artifact_write),
                "termination_reason": "EXECUTION_NOT_AUTHORIZED",
            }
        ep_spec = verified_arm_b["episode_spec"]
        manifest_sha_recorded = verified_arm_b["manifest_sha256"]
    else:
        gate_cfg = SingleEpisodeGateConfig(
            episode_id=episode_id,
            manifest_path=manifest_path,
            expected_manifest_sha256=expected_manifest_sha256,
            expected_horizon_steps=EXPECTED_CONTROL_STEPS,
            owner_authorized=owner_authorized,
            approve_remote_artifact_write=approve_remote_artifact_write,
            training_permitted=training_permitted,
            execution_authorized=execution_authorized,
        )
        auth = evaluate_single_episode_authorization(gate_cfg)
        if auth["status"] != "READY_FOR_SINGLE_EPISODE_EXECUTION":
            return {
                "status": auth["status"],
                "episode_id": episode_id,
                "manifest_integrity": auth["manifest_integrity"],
                "completed_control_steps": 0,
                "physics_substeps_executed": 0,
                "observation_frame_count": 0,
                "persisted": False,
                "training_occurred": False,
                "approve_remote_artifact_write": bool(approve_remote_artifact_write),
                "termination_reason": "EXECUTION_NOT_AUTHORIZED",
            }
        ep_spec = auth["episode_spec"]
        manifest_sha_recorded = expected_manifest_sha256
    active_backend = (
        backend
        if backend is not None
        else IsaacLabFrankaBackend(
            headless=True,
            episode_spec=ep_spec,
            controller_version=controller_version,
        )
    )
    frames: List[Dict[str, Any]] = []
    obs_indices: List[int] = []
    termination_reason = "COMPLETE_APPROACH"
    failure_error: Optional[str] = None
    shutdown_info: Dict[str, Any] = {"shutdown_ok": False, "shutdown_timed_out": False}
    startup_info: Dict[str, Any] = {}
    initial_state_audit: Dict[str, Any] = {}
    scene_integrity_pre: Optional[Dict[str, Any]] = None
    scene_integrity_post: Optional[Dict[str, Any]] = None
    abort_frame_snapshot: Optional[Dict[str, Any]] = None
    total_substeps = 0

    try:
        startup_info = active_backend.start()
        reset_info = active_backend.reset_episode(ep_spec)
        init_q = reset_info.get("initial_q_rad") if isinstance(reset_info, dict) else None
        init_dq = reset_info.get("initial_dq_rad_s") if isinstance(reset_info, dict) else None
        init_dq_nonzero = bool(
            isinstance(init_dq, list) and any(abs(float(v)) > 0.0 for v in init_dq)
        )
        initial_state_audit = {
            "after_reset_q_rad": init_q,
            "after_reset_dq_rad_s": init_dq,
            "initial_velocity_nonzero": init_dq_nonzero,
            "require_zero_initial_velocity": bool(require_zero_initial_velocity),
        }
        scene_integrity_pre = _run_stage_scene_integrity_check(
            active_backend,
            startup_info=startup_info,
            reset_info=reset_info if isinstance(reset_info, dict) else None,
            require_validation=require_scene_integrity_validation,
        )
        if require_zero_initial_velocity and init_dq_nonzero:
            termination_reason = "BLOCKED_NONZERO_INITIAL_VELOCITY"
            failure_error = f"Initial joint velocities are non-zero after reset: {init_dq!r}"
        elif scene_integrity_pre is not None and not scene_integrity_pre.get("SCENE_INTEGRITY_VERIFIED"):
            termination_reason = "ABORTED_PRE_SCENE_INTEGRITY"
            failure_error = f"Pre-execution scene integrity failed: {scene_integrity_pre.get('errors')}"
        else:
            for step_idx in range(effective_max_steps):
                raw_frame = active_backend.step_control(step_idx, EXPECTED_SUBSTEPS_PER_CONTROL)
                enriched, abort_reason = _enrich_and_validate_frame(
                    raw_frame,
                    step_idx,
                    enforce_velocity_limit_abort=enforce_velocity_limit_abort,
                )
                if enriched is not None:
                    frames.append(enriched)
                    total_substeps += EXPECTED_SUBSTEPS_PER_CONTROL
                    if step_idx in EXACT_OBS_STEP_INDICES:
                        obs_indices.append(step_idx)
                if abort_reason is not None:
                    termination_reason = abort_reason
                    failure_error = f"Control step {step_idx} aborted: {abort_reason}"
                    offending: List[Dict[str, Any]] = []
                    rq = raw_frame.get("q_rad") if isinstance(raw_frame, dict) else None
                    if isinstance(rq, list) and len(rq) == 7:
                        for j in range(7):
                            vj = float(rq[j])
                            lo = float(FRANKA_JOINT_LOWER_RAD[j])
                            hi = float(FRANKA_JOINT_UPPER_RAD[j])
                            if vj < lo:
                                offending.append({"joint": f"panda_joint{j+1}", "side": "LOWER", "q_rad": vj, "limit_rad": lo, "margin_rad": round(vj - lo, 9)})
                            elif vj > hi:
                                offending.append({"joint": f"panda_joint{j+1}", "side": "UPPER", "q_rad": vj, "limit_rad": hi, "margin_rad": round(hi - vj, 9)})
                    abort_frame_snapshot = {
                        "step_idx": int(step_idx),
                        "abort_reason": abort_reason,
                        "offending_position_joints": offending,
                        "q_rad": raw_frame.get("q_rad") if isinstance(raw_frame, dict) else None,
                        "dq_rad_s": raw_frame.get("dq_rad_s") if isinstance(raw_frame, dict) else None,
                        "q_target_rad": raw_frame.get("q_target_rad") if isinstance(raw_frame, dict) else None,
                        "applied_torque_nm": raw_frame.get("applied_torque_nm") if isinstance(raw_frame, dict) else None,
                        "contact_force_n": raw_frame.get("contact_force_n") if isinstance(raw_frame, dict) else None,
                        "peg_tip_position_m": raw_frame.get("peg_tip_position_m") if isinstance(raw_frame, dict) else None,
                        "hole_relative_position_m": raw_frame.get("hole_relative_position_m") if isinstance(raw_frame, dict) else None,
                        "task_stage": raw_frame.get("task_stage") if isinstance(raw_frame, dict) else None,
                    }
                    break
            if termination_reason == "COMPLETE_APPROACH":
                scene_integrity_post = _run_stage_scene_integrity_check(
                    active_backend,
                    startup_info=startup_info,
                    reset_info=reset_info if isinstance(reset_info, dict) else None,
                    require_validation=require_scene_integrity_validation,
                )
                if scene_integrity_post is not None and not scene_integrity_post.get("SCENE_INTEGRITY_VERIFIED"):
                    termination_reason = "ABORTED_POST_SCENE_INTEGRITY"
                    failure_error = f"Post-episode scene integrity failed: {scene_integrity_post.get('errors')}"
    except ValueError as exc:
        termination_reason = "ABORTED_CONTROLLER_REJECTION"
        failure_error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        termination_reason = "ABORTED_SIMULATOR_ERROR"
        failure_error = f"{type(exc).__name__}: {exc}"
    finally:
        shutdown_info = active_backend.shutdown()

    min_joint_margin_seen: Optional[float] = None
    min_joint_margin_joint: Optional[str] = None
    min_joint_margin_step: Optional[int] = None
    radial_errors: List[float] = []
    peg_z_values: List[float] = []
    for f in frames:
        lim = f.get("actuator_limits_telemetry") or {}
        margins = lim.get("joint_position_margin_rad")
        if isinstance(margins, list) and len(margins) == 7:
            step_min_idx = min(range(7), key=lambda idx: float(margins[idx]))
            step_min_val = float(margins[step_min_idx])
            if min_joint_margin_seen is None or step_min_val < min_joint_margin_seen:
                min_joint_margin_seen = round(step_min_val, 6)
                min_joint_margin_joint = f"panda_joint{step_min_idx + 1}"
                min_joint_margin_step = int(f.get("control_step_idx", 0))
        hr = f.get("hole_relative_position_m")
        if isinstance(hr, list) and len(hr) >= 2 and all(isinstance(v, (int, float)) for v in hr[:2]):
            radial_errors.append(round(float(math.hypot(float(hr[0]), float(hr[1]))), 6))
        pt = f.get("peg_tip_position_m")
        if isinstance(pt, list) and len(pt) >= 3 and isinstance(pt[2], (int, float)):
            peg_z_values.append(round(float(pt[2]), 6))

    diagnostic_summary: Optional[Dict[str, Any]] = (
        {
            "diagnostic_mode": True,
            "max_control_steps": effective_max_steps,
            "completed_control_steps": len(frames),
            "diagnostic_controller_override_from": diagnostic_override_from,
            "min_joint_limit_margin_rad": min_joint_margin_seen,
            "min_joint_limit_margin_joint": min_joint_margin_joint,
            "min_joint_limit_margin_step": min_joint_margin_step,
            "initial_radial_error_m": radial_errors[0] if radial_errors else None,
            "final_radial_error_m": radial_errors[-1] if radial_errors else None,
            "min_radial_error_m": min(radial_errors) if radial_errors else None,
            "max_radial_error_m": max(radial_errors) if radial_errors else None,
            "initial_peg_tip_z_m": peg_z_values[0] if peg_z_values else None,
            "final_peg_tip_z_m": peg_z_values[-1] if peg_z_values else None,
            "min_peg_tip_z_m": min(peg_z_values) if peg_z_values else None,
            "max_peg_tip_z_m": max(peg_z_values) if peg_z_values else None,
        }
        if diagnostic_mode
        else None
    )

    if diagnostic_mode:
        complete = (
            termination_reason == "COMPLETE_APPROACH"
            and len(frames) == effective_max_steps
            and total_substeps == effective_max_steps * EXPECTED_SUBSTEPS_PER_CONTROL
        )
        if not complete and termination_reason == "COMPLETE_APPROACH":
            termination_reason = "INCOMPLETE_TRAJECTORY"
    else:
        complete = (
            termination_reason == "COMPLETE_APPROACH"
            and len(frames) == EXPECTED_CONTROL_STEPS
            and total_substeps == EXPECTED_PHYSICS_SUBSTEPS
            and len(obs_indices) == EXPECTED_OBS_FRAMES
        )
        if not complete and termination_reason == "COMPLETE_APPROACH":
            termination_reason = "INCOMPLETE_TRAJECTORY"

    shutdown_ok = bool(shutdown_info.get("shutdown_ok"))
    shutdown_timed_out = bool(shutdown_info.get("shutdown_timed_out"))
    should_force_exit = bool(allow_forced_exit and complete and shutdown_timed_out and not shutdown_ok)

    payload: Dict[str, Any] = {
        "schema_version": "probe1_p23p_single_episode_v1.1",
        "episode_id": episode_id,
        "controller_commit": ctrl_prov["controller_commit"],
        "controller_version": ctrl_prov["controller_version"],
        "controller_source_path": ctrl_prov["controller_source_path"],
        "controller_implementation_sha256": ctrl_prov["controller_implementation_sha256"],
        "manifest_plan_sha256": manifest_sha_recorded,
        "episode_spec": ep_spec,
        "control_hz": int(ep_spec["control_hz"]),
        "obs_hz": int(ep_spec["obs_hz"]),
        "physics_dt_s": float(ep_spec["physics_dt_s"]),
        "decimation": int(ep_spec["decimation"]),
        "completed_control_steps": len(frames),
        "physics_substeps_executed": total_substeps,
        "observation_frame_count": len(obs_indices),
        "observation_step_indices": obs_indices,
        "termination_reason": termination_reason,
        "failure_error": failure_error,
        "shutdown_info": shutdown_info,
        "shutdown_mode": (
            "GRACEFUL"
            if shutdown_ok
            else ("FORCED_EXIT" if should_force_exit else "SHUTDOWN_INCOMPLETE")
        ),
        "training_occurred": False,
        "initial_state_audit": initial_state_audit,
        "scene_integrity_pre": scene_integrity_pre,
        "scene_integrity_post": scene_integrity_post,
        "startup_info": startup_info,
        "telemetry_frames": frames,
    }
    payload["payload_sha256"] = compute_canonical_payload_sha256(payload)
    validation = (
        {
            "qualified": True,
            "verdict": "DIAGNOSTIC_ONLY_NOT_DATASET",
            "errors": [],
        }
        if (diagnostic_mode and complete)
        else (
            validate_first_episode_payload(payload, expected_episode_id=episode_id)
            if complete
            else {
                "qualified": False,
                "verdict": "INCOMPLETE_TRAJECTORY",
                "errors": [failure_error or f"Incomplete trajectory: {termination_reason}"],
            }
        )
    )

    persistence_info: Optional[Dict[str, Any]] = None
    persisted = False
    if (
        not diagnostic_mode
        and complete
        and validation["qualified"]
        and approve_remote_artifact_write
        and output_path is not None
    ):
        persistence_info = write_and_verify_episode_atomically(
            payload, output_path, expected_episode_id=episode_id
        )
        persisted = bool(persistence_info.get("episode_independently_readable"))

    diagnostic_payload_handoff: Optional[Dict[str, Any]] = None
    if diagnostic_mode and diagnostic_payload_out is not None:
        from probe1_world_model.phase23ac29_diagnostic_artifact import (
            retain_diagnostic_artifact,
            validate_ephemeral_payload_path,
        )

        safe_diag_out = validate_ephemeral_payload_path(Path(diagnostic_payload_out))
        diagnostic_payload_handoff = retain_diagnostic_artifact(
            payload,
            safe_diag_out,
            allow_diagnostic_artifact_return=True,
            training_permitted=0,
            persistence_enabled=0,
            expected_episode_id=episode_id,
            expected_control_steps=len(frames) if frames else None,
        )

    if diagnostic_mode and complete and shutdown_ok:
        status = "DIAGNOSTIC_COMPLETED_GRACEFUL"
    elif diagnostic_mode and complete and should_force_exit:
        status = "DIAGNOSTIC_COMPLETED_WITH_FORCED_EXIT"
    elif diagnostic_mode and complete:
        status = "DIAGNOSTIC_COMPLETED_SHUTDOWN_UNVERIFIED"
    elif complete and validation["qualified"] and shutdown_ok:
        status = "EPISODE_COLLECTED_GRACEFUL"
    elif complete and validation["qualified"] and should_force_exit:
        status = "EPISODE_COLLECTED_WITH_FORCED_EXIT"
    elif complete and validation["qualified"]:
        status = "EPISODE_COLLECTED_SHUTDOWN_UNVERIFIED"
    else:
        status = termination_reason

    # Production post-run qualification adapter: routes actual collected frames through AC11 evaluator.
    from probe1_world_model.phase23ac8_qualification_spec import (
        FullEpisodeQualificationSpec,
        evaluate_full_episode_qualification,
    )

    qual_report_input = {
        "controller_version": ctrl_prov["controller_version"],
        "controller_implementation_sha256": ctrl_prov["controller_implementation_sha256"],
        "training_occurred": False,
        "completed_control_steps": len(frames),
        "physics_substeps_executed": total_substeps,
        "observation_frame_count": len(obs_indices),
        "scene_integrity_pre": scene_integrity_pre,
        "scene_integrity_post": scene_integrity_post,
        "abort_frame_snapshot": abort_frame_snapshot,
        "shutdown_mode": payload["shutdown_mode"],
        "diagnostic_mode": bool(diagnostic_mode),
        "validation": validation,
        "telemetry_frames": frames,
    }
    qualification_evaluation = evaluate_full_episode_qualification(
        qual_report_input,
        FullEpisodeQualificationSpec(
            episode_id=episode_id,
            controller_version=ctrl_prov["controller_version"],
            controller_commit=ctrl_prov["controller_commit"],
            controller_implementation_sha256=ctrl_prov["controller_implementation_sha256"],
        ),
        telemetry_frames=frames,
    )

    result: Dict[str, Any] = {
        "status": status,
        "schema_version": payload["schema_version"],
        "episode_id": episode_id,
        "controller_commit": ctrl_prov["controller_commit"],
        "controller_version": ctrl_prov["controller_version"],
        "controller_source_path": ctrl_prov["controller_source_path"],
        "controller_implementation_sha256": ctrl_prov["controller_implementation_sha256"],
        "manifest_plan_sha256": manifest_sha_recorded,
        "completed_control_steps": len(frames),
        "physics_substeps_executed": total_substeps,
        "observation_frame_count": len(obs_indices),
        "termination_reason": termination_reason,
        "failure_error": failure_error,
        "validation": validation,
        "payload_sha256": payload["payload_sha256"],
        "persisted": persisted,
        "persistence_info": persistence_info,
        "approve_remote_artifact_write": bool(approve_remote_artifact_write),
        "shutdown_info": shutdown_info,
        "shutdown_mode": payload["shutdown_mode"],
        "forced_exit_requested": should_force_exit,
        "enforce_velocity_limit_abort": bool(enforce_velocity_limit_abort),
        "initial_state_audit": initial_state_audit,
        "scene_integrity_pre": scene_integrity_pre,
        "scene_integrity_post": scene_integrity_post,
        "configured_scene_params": startup_info.get("configured_scene_params"),
        "abort_frame_snapshot": abort_frame_snapshot,
        "diagnostic_mode": bool(diagnostic_mode),
        "max_control_steps": int(effective_max_steps),
        "diagnostic_summary": diagnostic_summary,
        "diagnostic_payload_handoff": diagnostic_payload_handoff,
        "qualification_evaluation": qualification_evaluation,
        "training_occurred": False,
    }

    if should_force_exit:
        print(json.dumps(result, indent=2), flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        exit_fn(0)
    return result


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 2.3P single diagnostic episode collector.")
    parser.add_argument("--episode-id", default=TARGET_EPISODE_ID)
    parser.add_argument("--owner-authorized", action="store_true")
    parser.add_argument("--execution-authorized", type=int, default=0)
    parser.add_argument("--approve-remote-artifact-write", action="store_true")
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--allow-forced-exit", action="store_true")
    parser.add_argument("--enforce-velocity-limit-abort", action="store_true", default=True)
    parser.add_argument("--require-scene-integrity-validation", action="store_true", default=False)
    parser.add_argument(
        "--controller-version",
        choices=ALLOWED_CONTROLLER_VERSIONS,
        default=CONTROLLER_VERSION_V1,
    )
    parser.add_argument("--arm-b-manifest-path", type=Path, default=None)
    parser.add_argument("--expected-arm-b-manifest-sha256", type=str, default=None)
    parser.add_argument("--diagnostic-mode", action="store_true")
    parser.add_argument("--max-control-steps", type=int, default=None)
    parser.add_argument("--diagnostic-payload-out", type=Path, default=None)
    args = parser.parse_args(argv)

    res = run_single_diagnostic_episode(
        episode_id=args.episode_id,
        owner_authorized=args.owner_authorized,
        execution_authorized=args.execution_authorized,
        approve_remote_artifact_write=args.approve_remote_artifact_write,
        output_path=args.output_path,
        allow_forced_exit=args.allow_forced_exit,
        enforce_velocity_limit_abort=bool(args.enforce_velocity_limit_abort),
        require_scene_integrity_validation=bool(args.require_scene_integrity_validation),
        controller_version=str(args.controller_version),
        arm_b_manifest_path=args.arm_b_manifest_path,
        expected_arm_b_manifest_sha256=args.expected_arm_b_manifest_sha256,
        diagnostic_mode=bool(args.diagnostic_mode),
        max_control_steps=args.max_control_steps,
        diagnostic_payload_out=args.diagnostic_payload_out,
    )
    print(json.dumps(res, indent=2), flush=True)
    ok_prefixes = ("EPISODE_COLLECTED_", "DIAGNOSTIC_COMPLETED_")
    return 0 if any(str(res["status"]).startswith(p) for p in ok_prefixes) else 2


if __name__ == "__main__":
    raise SystemExit(main())
    