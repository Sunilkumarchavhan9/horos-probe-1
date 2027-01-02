"""Phase 2.3AC.33 — Isolated Offline End-to-End Controlled-Contact Harness.

Connects the isolated AC.32S timestep-invariant controller
(``FrankaContactTouchDiagnosticAC32S``) to deterministic mocked robot-state,
FK/orientation verification, 500 Hz contact/force sensor (4 wall filters),
artifact serialization, RPC transport, and shutdown interfaces.

Strictly offline:
- Zero Isaac Sim imports or calls.
- Zero Modal launches or GPU allocations.
- Zero dataset writes (``PERSISTENCE_ENABLED=0``).
- Zero model training (``TRAINING_PERMITTED=0``).
- Zero modification to V1, V2, V2.1, AC.32, or AC.32S.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from probe1_3d.franka_contact_touch_diagnostic_ac32s import (
    CONTROLLER_AC32S_VERSION,
    STAGE_ABORT,
    STAGE_COMPLETE,
    STAGE_CONTROLLED_DESCENT,
    STAGE_SAFE_RETRACTION,
    FrankaContactTouchDiagnosticAC32S,
)
from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_world_model.phase23ac29_diagnostic_artifact import (
    encode_diagnostic_artifact_bundle,
    receive_and_verify_diagnostic_artifact,
)

AC33_DIAGNOSTIC_CONTROLLER_ID = "probe1_ac33_ac32s_contact_touch_v1.0"
WALL_FILTER_NAMES = ("wall_pos_x", "wall_neg_x", "wall_pos_y", "wall_neg_y")
FOURTEEN_UNAPPROVED_PARAMS = (
    "contact_force_threshold_n",
    "abort_force_threshold_n",
    "descent_velocity_m_s",
    "max_descent_velocity_m_s",
    "descent_acceleration_limit_m_s2",
    "descent_step_limit_m",
    "max_descent_duration_s",
    "max_descent_steps",
    "contact_hold_duration_s",
    "retract_velocity_m_s",
    "retract_clearance_m",
    "max_below_rim_m",
    "descent_requires_fine_alignment",
    "max_dt_jump_ratio",
)


def validate_ac33_review_config(cfg: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Fail-closed validator ensuring AC.33 config cannot run with unresolved params."""
    errors: List[str] = []
    if not isinstance(cfg, dict):
        return False, ["config must be a dict"]
    if cfg.get("controller_version") != CONTROLLER_AC32S_VERSION:
        errors.append(f"controller_version mismatch: {cfg.get('controller_version')!r}")
    if cfg.get("diagnostic_id") != AC33_DIAGNOSTIC_CONTROLLER_ID:
        errors.append(f"diagnostic_id mismatch: {cfg.get('diagnostic_id')!r}")
    if cfg.get("training_permitted") != 0:
        errors.append("training_permitted must be 0")
    if cfg.get("persistence_enabled") != 0:
        errors.append("persistence_enabled must be 0")
    if cfg.get("execution_authorized") != 0:
        errors.append("execution_authorized must be 0")
    params = cfg.get("parameters")
    if not isinstance(params, dict):
        errors.append("missing parameters dict")
    else:
        for name in FOURTEEN_UNAPPROVED_PARAMS:
            if name not in params:
                errors.append(f"missing required parameter key: {name}")
            elif params[name] is None:
                errors.append(f"unapproved_null_parameter:{name}")
    return (len(errors) == 0), errors


def select_ac33_diagnostic_controller(
    *,
    requested_controller_id: str,
    diagnostic_mode: bool,
    config: Optional[Dict[str, Any]] = None,
    force_kwargs: Optional[Dict[str, Any]] = None,
) -> FrankaContactTouchDiagnosticAC32S:
    """Explicit controller-selection mock adapter with ZERO implicit fallback."""
    if not diagnostic_mode:
        raise ValueError("AC.33 controller selection requires diagnostic_mode=True")
    if requested_controller_id != AC33_DIAGNOSTIC_CONTROLLER_ID:
        raise ValueError(
            f"Unsupported controller_id={requested_controller_id!r}; "
            f"refusing implicit fallback (expected {AC33_DIAGNOSTIC_CONTROLLER_ID!r})"
        )
    if config is not None:
        ok, errs = validate_ac33_review_config(config)
        if not ok:
            raise ValueError(f"AC.33 config rejected fail-closed: {errs}")
    return FrankaContactTouchDiagnosticAC32S(**(force_kwargs or {}))


@dataclass
class OfflineFaultPlan:
    """Deterministic fault-injection knobs for offline end-to-end validation."""

    contact_mode: str = "normal"  # normal | early | delayed | none | excessive | alignment_unexpected
    contact_force_n: float = 1.5
    excessive_force_n: float = 40.0
    force_delay_steps: int = 0
    missing_contact_signal_at_step: Optional[int] = None
    invalid_force_at_step: Optional[int] = None
    timestep_jump_at_step: Optional[int] = None
    invalid_orientation_at_step: Optional[int] = None
    fk_error_at_step: Optional[int] = None
    retraction_stall: bool = False
    artifact_serialize_fail: bool = False
    rpc_transport_fail: bool = False
    shutdown_incomplete: bool = False
    max_steps: int = 120
    control_dt_s: float = 0.01
    physics_dt_s: float = 0.002


@dataclass
class OfflineHarnessResult:
    """Auditable outcome of a deterministic AC.33 offline end-to-end run."""

    final_stage: str
    stages_visited: List[str]
    abort_reason: Optional[str]
    termination_reason: Optional[str]
    contact_detected: bool
    contact_confirmed: bool
    payload_generated: bool
    artifact_returned: bool
    artifact_integrity_verified: bool
    shutdown_mode: str
    shutdown_lifecycle_complete: bool
    frames_recorded: int
    substeps_recorded: int
    diagnostic_accepted: bool
    errors: List[str] = field(default_factory=list)
    payload_sha256: Optional[str] = None


def run_ac33_offline_episode(
    *,
    ctrl_kwargs: Optional[Dict[str, Any]] = None,
    faults: Optional[OfflineFaultPlan] = None,
) -> OfflineHarnessResult:
    """Execute one deterministic mocked AC.32S contact-touch diagnostic episode."""
    plan = faults or OfflineFaultPlan()
    substeps_per_control = max(1, int(round(plan.control_dt_s / plan.physics_dt_s)))
    kwargs: Dict[str, Any] = {
        "descent_velocity_m_s": 0.02,
        "max_descent_velocity_m_s": 0.04,
        "descent_acceleration_limit_m_s2": 0.50,
        "descent_step_limit_m": 0.002,
        "retract_velocity_m_s": 0.04,
        "retract_clearance_m": 0.008,
        "max_dt_jump_ratio": 2.0,
        "contact_hold_duration_s": 0.03,
        "max_descent_duration_s": 0.60,
        "max_descent_steps": 60,
        "contact_force_threshold_n": 0.5,
        "abort_force_threshold_n": 25.0,
        "max_below_rim_m": 0.0,
        "descent_requires_fine_alignment": False,
        "expected_substeps_per_control": substeps_per_control,
    }
    if ctrl_kwargs:
        kwargs.update(ctrl_kwargs)

    ctrl = select_ac33_diagnostic_controller(
        requested_controller_id=AC33_DIAGNOSTIC_CONTROLLER_ID,
        diagnostic_mode=True,
        force_kwargs=kwargs,
    )

    hx, hy, hz = 0.45, 0.0, 0.035
    tip_pos = np.array([hx + 0.006, hy, hz + 0.008], dtype=np.float32)
    tip_vel = np.zeros((3,), dtype=np.float32)
    q = FRANKA_HOME_Q_RAD.copy()
    ts_ns = 0
    sim_step = 0
    descent_ticks = 0
    stages_visited: List[str] = []
    frames: List[Dict[str, Any]] = []
    errors: List[str] = []
    abort_reason: Optional[str] = None
    termination_reason: Optional[str] = None
    last_contact_detected = False
    last_contact_confirmed = False
    final_stage = STAGE_ABORT
    force_history: List[float] = []

    for step_idx in range(plan.max_steps):
        dt_s = plan.control_dt_s
        if plan.timestep_jump_at_step is not None and step_idx == plan.timestep_jump_at_step:
            dt_s = plan.control_dt_s * 5.0
        ts_ns += int(round(dt_s * 1e9))

        # External orientation & FK consistency guards (runner-level checks)
        if plan.invalid_orientation_at_step is not None and step_idx == plan.invalid_orientation_at_step:
            abort_reason = "invalid_peg_orientation"
            termination_reason = abort_reason
            final_stage = STAGE_ABORT
            stages_visited.append(STAGE_ABORT)
            errors.append(abort_reason)
            break

        if plan.fk_error_at_step is not None and step_idx == plan.fk_error_at_step:
            abort_reason = "fk_sim_inconsistency_exceeded"
            termination_reason = abort_reason
            final_stage = STAGE_ABORT
            stages_visited.append(STAGE_ABORT)
            errors.append(abort_reason)
            break

        # Determine true physical contact force for this step
        true_fz = 0.0
        if plan.contact_mode == "alignment_unexpected" and ctrl.stage in ("ALIGNMENT", STAGE_CONTROLLED_DESCENT):
            true_fz = plan.contact_force_n
        elif ctrl.stage == STAGE_CONTROLLED_DESCENT:
            if plan.contact_mode == "early" and descent_ticks >= 1:
                true_fz = plan.contact_force_n
            elif plan.contact_mode == "normal" and descent_ticks >= 4:
                true_fz = plan.contact_force_n
            elif plan.contact_mode == "delayed" and descent_ticks >= 12:
                true_fz = plan.contact_force_n
            elif plan.contact_mode == "excessive" and descent_ticks >= 2:
                true_fz = plan.excessive_force_n
        elif ctrl.stage in ("CONTACT_DETECTION", "CONTACT_HOLD") and plan.contact_mode != "none":
            true_fz = plan.contact_force_n

        force_history.append(true_fz)
        delayed_idx = len(force_history) - 1 - plan.force_delay_steps
        measured_fz = force_history[delayed_idx] if delayed_idx >= 0 else 0.0

        sensor_valid = True
        cf_vec: Optional[np.ndarray] = np.array([0.0, 0.0, measured_fz], dtype=np.float32)
        substep_norms: List[float] = [abs(measured_fz)] * substeps_per_control

        if plan.missing_contact_signal_at_step is not None and step_idx == plan.missing_contact_signal_at_step:
            sensor_valid = False
            cf_vec = None
        if plan.invalid_force_at_step is not None and step_idx == plan.invalid_force_at_step:
            cf_vec = np.array([math.nan, 0.0, 0.0], dtype=np.float32)

        res = ctrl.step(
            step_idx=step_idx,
            q_curr=q,
            hole_center_xyz=(hx, hy, hz),
            contact_force_n=cf_vec,
            control_dt_s=dt_s,
            timestamp_ns=ts_ns,
            peg_tip_pos_m=tip_pos,
            peg_tip_velocity_m_s=tip_vel,
            contact_sensor_valid=sensor_valid,
            substep_force_norms_n=substep_norms,
            peg_quat_wxyz=(0.0, 1.0, 0.0, 0.0),
        )

        if not stages_visited or stages_visited[-1] != res.stage:
            stages_visited.append(res.stage)
        final_stage = res.stage
        last_contact_detected = res.contact_detected
        last_contact_confirmed = res.contact_confirmed
        termination_reason = res.termination_reason

        # Record 500 Hz substep records
        substeps: List[Dict[str, Any]] = []
        for s_i in range(substeps_per_control):
            sim_step += 1
            s_ts = ts_ns - int(round((substeps_per_control - 1 - s_i) * plan.physics_dt_s * 1e9))
            substeps.append(
                {
                    "substep_idx": s_i,
                    "simulation_step": sim_step,
                    "timestamp_ns": s_ts,
                    "dt_s": plan.physics_dt_s,
                    "status": "AVAILABLE" if sensor_valid else "UNAVAILABLE",
                    "source": "force_matrix_w",
                    "coordinate_frame": "world",
                    "units": "N",
                    "filter_names": list(WALL_FILTER_NAMES),
                    "contact_force_n": [0.0, 0.0, float(measured_fz)] if sensor_valid else None,
                    "contact_force_norm_n": float(abs(measured_fz)) if sensor_valid else None,
                    "per_filter_vectors_n": [[0.0, 0.0, float(measured_fz)], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
                    if sensor_valid
                    else None,
                    "per_filter_norms_n": [float(abs(measured_fz)), 0.0, 0.0, 0.0] if sensor_valid else None,
                }
            )

        frames.append(
            {
                "control_step_idx": step_idx,
                "simulation_step": sim_step,
                "timestamp_ns": ts_ns,
                "dt_s": dt_s,
                "task_stage": res.stage,
                "q_rad": [float(x) for x in q],
                "dq_rad_s": [0.0] * 7,
                "q_target_rad": [float(x) for x in res.q_target],
                "peg_tip_position_m": [float(x) for x in tip_pos],
                "substep_contact_forces": substeps,
            }
        )

        if res.rejected:
            abort_reason = res.abort_reason
            errors.append(res.abort_reason or "controller_aborted")
            break

        if res.stage == STAGE_CONTROLLED_DESCENT:
            descent_ticks += 1

        # Integrate mocked plant motion (except when retraction_stall is injected)
        dx, dy, dz = res.commanded_cartesian_delta_m
        if plan.retraction_stall and res.stage == STAGE_SAFE_RETRACTION:
            tip_pos = np.array([tip_pos[0], tip_pos[1], hz + 0.002], dtype=np.float32)
            dx, dy, dz = 0.0, 0.0, 0.0
        tip_pos = tip_pos + np.array([dx, dy, dz], dtype=np.float32)
        q = res.q_target.copy()

        if res.stage == STAGE_COMPLETE:
            break

    if final_stage == STAGE_SAFE_RETRACTION and plan.retraction_stall:
        abort_reason = "retraction_failed_horizon_reached"
        termination_reason = abort_reason
        errors.append(abort_reason)

    payload: Dict[str, Any] = {
        "schema_version": "probe1_p23p_single_episode_v1.1",
        "episode_id": "ac33_offline_contact_touch_00",
        "controller_version": CONTROLLER_AC32S_VERSION,
        "training_occurred": False,
        "telemetry_frames": frames,
    }

    # Simulated artifact serialization + RPC transfer + dual SHA-256 verification
    payload_generated = False
    artifact_returned = False
    artifact_verified = False
    payload_sha: Optional[str] = None

    if plan.artifact_serialize_fail:
        errors.append("artifact_serialization_failed")
    else:
        try:
            bundle = encode_diagnostic_artifact_bundle(
                payload,
                allow_diagnostic_artifact_return=True,
            )
            payload_generated = True
            if plan.rpc_transport_fail:
                errors.append("rpc_transport_failed")
            else:
                artifact_returned = True
                with tempfile.TemporaryDirectory() as td:
                    out_p = Path(td) / "ac33_offline_verify.json"
                    ver = receive_and_verify_diagnostic_artifact(
                        bundle,
                        out_p,
                        expected_episode_id="ac33_offline_contact_touch_00",
                        allow_diagnostic_artifact_return=True,
                    )
                artifact_verified = bool(ver.get("ARTIFACT_INTEGRITY_VERIFIED"))
                payload_sha = ver.get("computed_sha256")
                if not artifact_verified:
                    errors.extend(ver.get("errors", []))
        except Exception as exc:
            errors.append(f"artifact_pipeline_error:{exc}")

    shutdown_mode = "SHUTDOWN_INCOMPLETE" if plan.shutdown_incomplete else "GRACEFUL"
    shutdown_complete = shutdown_mode == "GRACEFUL"
    total_substeps = sum(len(fr["substep_contact_forces"]) for fr in frames)
    diag_accepted = bool(
        final_stage == STAGE_COMPLETE
        and last_contact_detected
        and last_contact_confirmed
        and artifact_verified
        and abort_reason is None
    )

    return OfflineHarnessResult(
        final_stage=final_stage,
        stages_visited=stages_visited,
        abort_reason=abort_reason,
        termination_reason=termination_reason,
        contact_detected=last_contact_detected,
        contact_confirmed=last_contact_confirmed,
        payload_generated=payload_generated,
        artifact_returned=artifact_returned,
        artifact_integrity_verified=artifact_verified,
        shutdown_mode=shutdown_mode,
        shutdown_lifecycle_complete=shutdown_complete,
        frames_recorded=len(frames),
        substeps_recorded=total_substeps,
        diagnostic_accepted=diag_accepted,
        errors=errors,
        payload_sha256=payload_sha,
    )
