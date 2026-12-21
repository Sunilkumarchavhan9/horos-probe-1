"""Read-only live actuator and articulation telemetry instrumentation.

Strictly read-only: NEVER modifies robot behavior, actuator config, physics settings,
controller commands, or simulation timing. Missing simulator attributes are explicitly
recorded as ``None`` with availability metadata — never fabricated as zeros.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

TELEMETRY_SCHEMA_VERSION = "probe1_actuator_telemetry_v1.0"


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

    availability = {
        "actuators": "AVAILABLE" if actuators_out else "UNAVAILABLE",
        "solver_iterations": (
            "AVAILABLE"
            if solver_info["solver_position_iteration_count"] is not None
            else "UNAVAILABLE"
        ),
    }

    return {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "read_only": True,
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
    peg_tip_pos_m: Any = None,
    cartesian_vel_m_s: Any = None,
    contact_force_n: Any = None,
    collision_state: Optional[bool] = None,
) -> Dict[str, Any]:
    """Capture one 100 Hz read-only articulation & robot-state sample.

    Missing simulator signals are explicitly recorded as ``None``.
    """
    data = getattr(franka, "data", None)
    q_pos = _safe_float_list(getattr(data, "joint_pos", None), max_len=7) if data is not None else None
    q_vel = _safe_float_list(getattr(data, "joint_vel", None), max_len=7) if data is not None else None
    q_acc = _safe_float_list(getattr(data, "joint_acc", None), max_len=7) if data is not None else None
    applied_effort = _safe_float_list(getattr(data, "applied_torque", None), max_len=7) if data is not None else None
    computed_effort = _safe_float_list(getattr(data, "computed_torque", None), max_len=7) if data is not None else None
    measured_cmd = _safe_float_list(getattr(data, "joint_pos_target", None), max_len=7) if data is not None else None
    q_tgt = _safe_float_list(q_target_rad, max_len=7)

    return {
        "step_idx": int(step_idx),
        "timestamp_s": round(float(timestamp_s), 6),
        "raw_joint_positions_rad": q_pos,
        "raw_joint_velocities_rad_s": q_vel,
        "joint_accelerations_rad_s2": q_acc,
        "applied_joint_efforts_nm": applied_effort,
        "computed_joint_efforts_nm": computed_effort,
        "joint_targets_rad": q_tgt,
        "measured_actuator_commands_rad": measured_cmd,
        "peg_tip_pos_m": _safe_float_list(peg_tip_pos_m, max_len=3),
        "cartesian_vel_m_s": _safe_float_list(cartesian_vel_m_s, max_len=3),
        "contact_force_n": _safe_float_list(contact_force_n, max_len=3),
        "collision_state": collision_state,
        "availability": {
            "raw_joint_positions_rad": "AVAILABLE" if q_pos is not None else "UNAVAILABLE",
            "raw_joint_velocities_rad_s": "AVAILABLE" if q_vel is not None else "UNAVAILABLE",
            "joint_accelerations_rad_s2": "AVAILABLE" if q_acc is not None else "UNAVAILABLE",
            "applied_joint_efforts_nm": "AVAILABLE" if applied_effort is not None else "UNAVAILABLE",
            "computed_joint_efforts_nm": "AVAILABLE" if computed_effort is not None else "UNAVAILABLE",
            "measured_actuator_commands_rad": "AVAILABLE" if measured_cmd is not None else "UNAVAILABLE",
        },
    }


def write_actuator_telemetry_sidecar(
    output_path: Path,
    *,
    episode_id: str,
    config_snapshot: Dict[str, Any],
    frames: List[Dict[str, Any]],
) -> Path:
    """Persist read-only actuator & 100 Hz articulation telemetry to a sidecar JSON file."""
    payload = {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "episode_id": episode_id,
        "read_only": True,
        "num_frames": len(frames),
        "config_snapshot": config_snapshot,
        "frames": frames,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path
