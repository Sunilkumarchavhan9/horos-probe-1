"""Read-only live actuator and articulation telemetry instrumentation.

Strictly read-only: NEVER modifies robot behavior, actuator config, physics settings,
controller commands, or simulation timing. Missing simulator attributes are explicitly
recorded as ``None`` with availability metadata — never fabricated as zeros.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TELEMETRY_SCHEMA_VERSION = "probe1_actuator_telemetry_v1.1"

DEFAULT_TELEMETRY_UNITS: Dict[str, str] = {
    "timestamp_s": "s",
    "raw_joint_positions_rad": "rad",
    "raw_joint_velocities_rad_s": "rad/s",
    "joint_accelerations_rad_s2": "rad/s^2",
    "applied_joint_efforts_nm": "N*m",
    "computed_joint_efforts_nm": "N*m",
    "joint_targets_rad": "rad",
    "velocity_targets_rad_s": "rad/s",
    "measured_actuator_commands_rad": "rad",
    "peg_tip_pos_m": "m",
    "cartesian_vel_m_s": "m/s",
    "contact_force_n": "N",
    "physics_dt_s": "s",
}

_STEP_VECTOR_FIELDS: Tuple[str, ...] = (
    "raw_joint_positions_rad",
    "raw_joint_velocities_rad_s",
    "joint_accelerations_rad_s2",
    "applied_joint_efforts_nm",
    "computed_joint_efforts_nm",
    "joint_targets_rad",
    "velocity_targets_rad_s",
    "measured_actuator_commands_rad",
    "peg_tip_pos_m",
    "cartesian_vel_m_s",
    "contact_force_n",
)


def _safe_float_list(value: Any, *, max_len: Optional[int] = None) -> Optional[List[Optional[float]]]:
    """Convert a tensor/array/sequence to finite Python floats without mutating the source."""
    if value is None:
        return None
    try:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        if hasattr(value, "tolist"):
            raw = value.tolist()
        elif isinstance(value, (list, tuple)):
            raw = list(value)
        else:
            f = float(value)
            return [round(f, 6) if math.isfinite(f) else None]
        # Flatten leading batch dim [1, N] -> [N]
        if raw and isinstance(raw[0], (list, tuple)):
            raw = list(raw[0])
        out: List[Optional[float]] = []
        for x in raw[:max_len] if max_len is not None else raw:
            fx = float(x)
            out.append(round(fx, 6) if math.isfinite(fx) else None)
        return out
    except Exception:
        return None


def _safe_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, str, int)):
        return value
    try:
        f = float(value)
        return round(f, 6) if math.isfinite(f) else None
    except Exception:
        return str(value)


def extract_actuator_config_snapshot(franka: Any, *, physics_dt_s: Optional[float] = None, decimation: Optional[int] = None) -> Dict[str, Any]:
    """Read-only snapshot of live Franka actuators and articulation solver settings."""
    actuators_out: Dict[str, Any] = {}
    act_dict = getattr(franka, "actuators", None)
    if isinstance(act_dict, dict):
        for group_name, act in act_dict.items():
            cfg = getattr(act, "cfg", None)
            actuators_out[group_name] = {
                "actuator_type": type(act).__name__,
                "drive_mode": _safe_scalar(getattr(cfg, "drive_mode", None)) if cfg is not None else None,
                "stiffness": _safe_float_list(getattr(act, "stiffness", None) if getattr(act, "stiffness", None) is not None else getattr(cfg, "stiffness", None)),
                "damping": _safe_float_list(getattr(act, "damping", None) if getattr(act, "damping", None) is not None else getattr(cfg, "damping", None)),
                "armature": _safe_float_list(getattr(act, "armature", None) if getattr(act, "armature", None) is not None else getattr(cfg, "armature", None)),
                "effort_limit": _safe_float_list(getattr(act, "effort_limit", None) if getattr(act, "effort_limit", None) is not None else getattr(cfg, "effort_limit_sim", None)),
                "velocity_limit": _safe_float_list(getattr(act, "velocity_limit", None) if getattr(act, "velocity_limit", None) is not None else getattr(cfg, "velocity_limit_sim", None)),
            }

    artic_cfg = getattr(franka, "cfg", None)
    spawn = getattr(artic_cfg, "spawn", None) if artic_cfg is not None else None
    artic_props = getattr(spawn, "articulation_props", None) if spawn is not None else None
    rigid_props = getattr(spawn, "rigid_props", None) if spawn is not None else None

    solver_info = {
        "solver_position_iteration_count": _safe_scalar(getattr(artic_props, "solver_position_iteration_count", None)),
        "solver_velocity_iteration_count": _safe_scalar(getattr(artic_props, "solver_velocity_iteration_count", None)),
        "enabled_self_collisions": _safe_scalar(getattr(artic_props, "enabled_self_collisions", None)),
        "disable_gravity": _safe_scalar(getattr(rigid_props, "disable_gravity", None)),
        "physics_dt_s": _safe_scalar(physics_dt_s),
        "decimation": _safe_scalar(decimation),
    }

    raw_joint_names = getattr(franka, "joint_names", None)
    joint_names: Optional[List[str]] = None
    if isinstance(raw_joint_names, (list, tuple)) and raw_joint_names:
        joint_names = [str(n) for n in raw_joint_names]

    availability = {
        "actuators": "AVAILABLE" if actuators_out else "UNAVAILABLE",
        "joint_names": "AVAILABLE" if joint_names is not None else "UNAVAILABLE",
        "solver_iterations": (
            "AVAILABLE"
            if solver_info["solver_position_iteration_count"] is not None
            else "UNAVAILABLE"
        ),
        "physics_timing": (
            "AVAILABLE"
            if solver_info["physics_dt_s"] is not None and solver_info["decimation"] is not None
            else "UNAVAILABLE"
        ),
    }

    return {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "read_only": True,
        "joint_names": joint_names,
        "units": dict(DEFAULT_TELEMETRY_UNITS),
        "actuators": actuators_out if actuators_out else None,
        "articulation_and_solver": solver_info,
        "availability": availability,
    }


def capture_articulation_step_telemetry(
    *,
    step_idx: int,
    timestamp_s: float,
    franka: Any,
    q_target_rad: Any,
    q_vel_target_rad_s: Any = None,
    peg_tip_pos_m: Any = None,
    cartesian_vel_m_s: Any = None,
    contact_force_n: Any = None,
    collision_state: Optional[bool] = None,
) -> Dict[str, Any]:
    """Capture one 100 Hz read-only articulation & robot-state sample.

    Missing or non-finite simulator signals are explicitly recorded as ``None``
    (JSON ``null``) with ``UNAVAILABLE`` status — never fabricated as zeros.
    """
    if not math.isfinite(float(timestamp_s)):
        raise ValueError(f"timestamp_s must be finite, got {timestamp_s!r}.")

    data = getattr(franka, "data", None)
    q_pos = _safe_float_list(getattr(data, "joint_pos", None), max_len=7) if data is not None else None
    q_vel = _safe_float_list(getattr(data, "joint_vel", None), max_len=7) if data is not None else None
    q_acc = _safe_float_list(getattr(data, "joint_acc", None), max_len=7) if data is not None else None
    applied_effort = _safe_float_list(getattr(data, "applied_torque", None), max_len=7) if data is not None else None
    computed_effort = _safe_float_list(getattr(data, "computed_torque", None), max_len=7) if data is not None else None
    measured_cmd = _safe_float_list(getattr(data, "joint_pos_target", None), max_len=7) if data is not None else None
    q_vel_tgt = (
        _safe_float_list(q_vel_target_rad_s, max_len=7)
        if q_vel_target_rad_s is not None
        else (_safe_float_list(getattr(data, "joint_vel_target", None), max_len=7) if data is not None else None)
    )
    q_tgt = _safe_float_list(q_target_rad, max_len=7)
    tip_pos = _safe_float_list(peg_tip_pos_m, max_len=3)
    cart_vel = _safe_float_list(cartesian_vel_m_s, max_len=3)
    c_force = _safe_float_list(contact_force_n, max_len=3)

    values: Dict[str, Any] = {
        "raw_joint_positions_rad": q_pos,
        "raw_joint_velocities_rad_s": q_vel,
        "joint_accelerations_rad_s2": q_acc,
        "applied_joint_efforts_nm": applied_effort,
        "computed_joint_efforts_nm": computed_effort,
        "joint_targets_rad": q_tgt,
        "velocity_targets_rad_s": q_vel_tgt,
        "measured_actuator_commands_rad": measured_cmd,
        "peg_tip_pos_m": tip_pos,
        "cartesian_vel_m_s": cart_vel,
        "contact_force_n": c_force,
    }

    non_finite_fields: List[str] = []
    non_finite_count = 0
    availability: Dict[str, str] = {}
    for field_name, vec in values.items():
        if vec is None:
            availability[field_name] = "UNAVAILABLE"
        else:
            null_entries = sum(1 for item in vec if item is None)
            if null_entries > 0:
                non_finite_fields.append(field_name)
                non_finite_count += null_entries
                availability[field_name] = "PARTIAL_NON_FINITE"
            else:
                availability[field_name] = "AVAILABLE"
    availability["collision_state"] = "AVAILABLE" if collision_state is not None else "UNAVAILABLE"

    return {
        "step_idx": int(step_idx),
        "timestamp_s": round(float(timestamp_s), 6),
        **values,
        "collision_state": collision_state,
        "finite_check": {
            "all_present_values_finite": non_finite_count == 0,
            "non_finite_count": non_finite_count,
            "non_finite_fields": non_finite_fields,
        },
        "availability": availability,
    }


def serialize_telemetry_json(payload: Dict[str, Any]) -> str:
    """Deterministic canonical JSON serialization (sorted keys, no NaN/Infinity)."""
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def compute_telemetry_sha256(payload: Dict[str, Any]) -> str:
    """Compute SHA-256 hex digest of deterministically serialized telemetry payload."""
    return hashlib.sha256(serialize_telemetry_json(payload).encode("utf-8")).hexdigest()


def validate_telemetry_sidecar(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a read-only actuator telemetry sidecar payload.

    Returns a structured report with ``passed`` and ``errors`` without mutating input.
    """
    errors: List[str] = []
    if not isinstance(payload, dict):
        return {"passed": False, "errors": ["Payload must be a JSON object."]}
    if payload.get("schema_version") not in ("probe1_actuator_telemetry_v1.0", TELEMETRY_SCHEMA_VERSION):
        errors.append(f"Unsupported schema_version: {payload.get('schema_version')!r}.")
    if payload.get("read_only") is not True:
        errors.append("read_only flag must be strictly True.")

    frames = payload.get("frames")
    if not isinstance(frames, list):
        errors.append("frames must be a list.")
        return {"passed": False, "errors": errors}
    if payload.get("num_frames") != len(frames):
        errors.append(f"num_frames ({payload.get('num_frames')}) != len(frames) ({len(frames)}).")

    prev_step = -1
    prev_t = -1.0
    for idx, fr in enumerate(frames):
        if not isinstance(fr, dict):
            errors.append(f"frames[{idx}] must be an object.")
            continue
        step = fr.get("step_idx")
        ts = fr.get("timestamp_s")
        if isinstance(step, bool) or not isinstance(step, int) or step <= prev_step:
            errors.append(f"frames[{idx}].step_idx ({step!r}) must be a non-bool integer and strictly increase (prev={prev_step}).")
        else:
            prev_step = step
        if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(float(ts)) or float(ts) <= prev_t:
            errors.append(f"frames[{idx}].timestamp_s ({ts!r}) must be finite and strictly increase (prev={prev_t}).")
        else:
            prev_t = float(ts)
        avail = fr.get("availability", {})
        if isinstance(avail, dict):
            for field_name in _STEP_VECTOR_FIELDS:
                if avail.get(field_name) == "UNAVAILABLE" and fr.get(field_name) is not None:
                    errors.append(
                        f"frames[{idx}].{field_name} is marked UNAVAILABLE but contains non-null data."
                    )
                vec = fr.get(field_name)
                if vec is not None:
                    if not isinstance(vec, list):
                        errors.append(f"frames[{idx}].{field_name} must be a list or null.")
                    else:
                        for j, elem in enumerate(vec):
                            if elem is not None and (
                                not isinstance(elem, (int, float)) or not math.isfinite(float(elem))
                            ):
                                errors.append(f"frames[{idx}].{field_name}[{j}] is non-finite: {elem!r}.")

    return {
        "passed": len(errors) == 0,
        "schema_version": payload.get("schema_version"),
        "num_frames": len(frames),
        "errors": errors,
    }


def write_actuator_telemetry_sidecar(
    output_path: Path,
    *,
    episode_id: str,
    config_snapshot: Dict[str, Any],
    frames: List[Dict[str, Any]],
) -> Path:
    """Persist read-only actuator & 100 Hz articulation telemetry to a deterministic sidecar JSON file."""
    payload = {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "episode_id": episode_id,
        "read_only": True,
        "num_frames": len(frames),
        "config_snapshot": config_snapshot,
        "frames": frames,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialize_telemetry_json(payload), encoding="utf-8")
    return output_path
