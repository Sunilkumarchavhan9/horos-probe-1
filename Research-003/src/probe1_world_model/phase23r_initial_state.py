"""Phase 2.3R — Deterministic Franka 9-DoF initial-state contract & validation.

Implements explicit, auditable initial-state strategies without silently modifying
historical defaults, actuator limits, the canonical pilot manifest, or the pinned
Smoke-25 controller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FRANKA_MAX_JOINT_VEL_RAD_S,
)

INITIAL_STATE_CONTRACT_VERSION = "probe1_initial_state_contract_v1.0"
CANONICAL_ARM_JOINT_NAMES: Tuple[str, ...] = tuple(f"panda_joint{i}" for i in range(1, 8))
CANONICAL_FINGER_JOINT_NAMES: Tuple[str, ...] = ("panda_finger_joint1", "panda_finger_joint2")
DEFAULT_FINGER_OPEN_Q_M: Tuple[float, float] = (0.04, 0.04)
DEFAULT_FINGER_ZERO_DQ_M_S: Tuple[float, float] = (0.0, 0.0)


class InitialStateStrategy(str, Enum):
    PRESERVE_SPAWN = "PRESERVE_SPAWN"
    EXPLICIT_HOME_ZERO_VEL = "EXPLICIT_HOME_ZERO_VEL"
    CANONICAL_TASK_STATE = "CANONICAL_TASK_STATE"


@dataclass(frozen=True)
class InitialStateContract:
    """Versioned initial-state contract for deterministic Franka episode starts."""

    schema_version: str = INITIAL_STATE_CONTRACT_VERSION
    strategy: InitialStateStrategy = InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL
    arm_q_rad: Optional[Tuple[float, ...]] = field(
        default_factory=lambda: tuple(float(x) for x in FRANKA_HOME_Q_RAD.tolist())
    )
    arm_dq_rad_s: Optional[Tuple[float, ...]] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    finger_q_m: Tuple[float, float] = DEFAULT_FINGER_OPEN_Q_M
    finger_dq_m_s: Tuple[float, float] = DEFAULT_FINGER_ZERO_DQ_M_S
    readback_atol: float = 0.0


def resolve_arm_and_finger_joint_ids(joint_names: List[str]) -> Tuple[List[int], List[int]]:
    """Resolve canonical 7 arm + 2 finger joint indices from articulation joint_names."""
    if not joint_names:
        raise ValueError("joint_names must be non-empty.")
    name_to_idx = {str(n): i for i, n in enumerate(joint_names)}
    missing_arm = [n for n in CANONICAL_ARM_JOINT_NAMES if n not in name_to_idx]
    if missing_arm:
        raise ValueError(f"Missing required Franka arm joints: {missing_arm}")
    arm_ids = [name_to_idx[n] for n in CANONICAL_ARM_JOINT_NAMES]
    finger_ids = [name_to_idx[n] for n in CANONICAL_FINGER_JOINT_NAMES if n in name_to_idx]
    return arm_ids, finger_ids


def build_full_articulation_state(
    *,
    joint_names: List[str],
    arm_q_rad: Tuple[float, ...],
    arm_dq_rad_s: Tuple[float, ...],
    finger_q_m: Tuple[float, float] = DEFAULT_FINGER_OPEN_Q_M,
    finger_dq_m_s: Tuple[float, float] = DEFAULT_FINGER_ZERO_DQ_M_S,
) -> Tuple[np.ndarray, np.ndarray, List[int], List[int]]:
    """Build complete (1, N) float32 joint position and velocity arrays in articulation order."""
    if len(arm_q_rad) != 7 or len(arm_dq_rad_s) != 7:
        raise ValueError("arm_q_rad and arm_dq_rad_s must each have length 7.")
    arm_ids, finger_ids = resolve_arm_and_finger_joint_ids(joint_names)
    n_dof = len(joint_names)
    q_full = np.zeros((1, n_dof), dtype=np.float32)
    dq_full = np.zeros((1, n_dof), dtype=np.float32)
    for k, j_idx in enumerate(arm_ids):
        q_full[0, j_idx] = float(arm_q_rad[k])
        dq_full[0, j_idx] = float(arm_dq_rad_s[k])
    for k, j_idx in enumerate(finger_ids):
        q_full[0, j_idx] = float(finger_q_m[k]) if k < len(finger_q_m) else 0.0
        dq_full[0, j_idx] = float(finger_dq_m_s[k]) if k < len(finger_dq_m_s) else 0.0
    if not bool(np.all(np.isfinite(q_full)) and np.all(np.isfinite(dq_full))):
        raise ValueError("Initial articulation state contains non-finite values.")
    return q_full, dq_full, arm_ids, finger_ids


def validate_initial_state_snapshot(
    *,
    q_rad: Optional[List[float]],
    dq_rad_s: Optional[List[float]],
    peg_tip_pos_m: Optional[List[float]] = None,
    peg_tip_vel_m_s: Optional[List[float]] = None,
    hole_relative_pos_m: Optional[List[float]] = None,
    contact_available: Optional[bool] = None,
    contract: Optional[InitialStateContract] = None,
) -> Dict[str, Any]:
    """Structured fail-closed validation of initial arm joint positions & velocities."""
    errors: List[str] = []
    if q_rad is None or len(q_rad) != 7 or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in q_rad):
        errors.append("initial q_rad missing, wrong length, or non-finite.")
    if dq_rad_s is None or len(dq_rad_s) != 7 or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in dq_rad_s):
        errors.append("initial dq_rad_s missing, wrong length, or non-finite.")

    pos_in_limits = False
    vel_in_limits = False
    if not errors:
        q_arr = np.asarray(q_rad, dtype=np.float64)
        dq_arr = np.asarray(dq_rad_s, dtype=np.float64)
        pos_in_limits = bool(
            np.all(q_arr >= FRANKA_JOINT_LOWER_RAD) and np.all(q_arr <= FRANKA_JOINT_UPPER_RAD)
        )
        vel_in_limits = bool(np.all(np.abs(dq_arr) <= FRANKA_MAX_JOINT_VEL_RAD_S))
        if not pos_in_limits:
            errors.append("initial q_rad violates official Franka joint position limits.")
        if not vel_in_limits:
            errors.append("initial dq_rad_s violates official Franka joint velocity limits.")
        if contract is not None and contract.strategy in (
            InitialStateStrategy.EXPLICIT_HOME_ZERO_VEL,
            InitialStateStrategy.CANONICAL_TASK_STATE,
        ):
            if contract.arm_q_rad is None or contract.arm_dq_rad_s is None:
                errors.append("contract missing required arm_q_rad or arm_dq_rad_s.")
            else:
                q_exp = np.asarray(contract.arm_q_rad, dtype=np.float64)
                dq_exp = np.asarray(contract.arm_dq_rad_s, dtype=np.float64)
                if not bool(np.allclose(q_arr, q_exp, atol=contract.readback_atol, rtol=0.0)):
                    errors.append("initial q_rad does not match contract arm_q_rad.")
                if not bool(np.allclose(dq_arr, dq_exp, atol=contract.readback_atol, rtol=0.0)):
                    errors.append("initial dq_rad_s does not match contract arm_dq_rad_s.")

    return {
        "valid": len(errors) == 0,
        "schema_version": INITIAL_STATE_CONTRACT_VERSION,
        "strategy": contract.strategy.value if contract is not None else None,
        "q_rad": q_rad,
        "dq_rad_s": dq_rad_s,
        "position_within_limits": pos_in_limits,
        "velocity_within_limits": vel_in_limits,
        "peg_tip_pos_m": peg_tip_pos_m,
        "peg_tip_vel_m_s": peg_tip_vel_m_s,
        "hole_relative_pos_m": hole_relative_pos_m,
        "contact_available": contact_available,
        "errors": errors,
    }


def _array_to_flat_floats(val: Any) -> Optional[np.ndarray]:
    """Convert a NumPy array or PyTorch tensor (including CUDA) to a flat float64 ndarray."""
    if val is None:
        return None
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    return np.asarray(val, dtype=np.float64).reshape(-1)


def _match_articulation_tensor(arr: np.ndarray, ref: Any) -> Any:
    """Convert ndarray to a PyTorch tensor matching ref.device/ref.dtype when ref is a tensor."""
    if ref is not None and hasattr(ref, "device") and hasattr(ref, "dtype") and hasattr(ref, "detach"):
        import torch  # type: ignore  # lazy import for CPU-only CI without torch

        return torch.as_tensor(arr, device=ref.device, dtype=ref.dtype)
    return arr


def apply_deterministic_initial_state(
    *,
    franka: Any,
    joint_names: List[str],
    contract: InitialStateContract,
) -> Dict[str, Any]:
    """Apply Strategy A/B/C deterministically to a Franka articulation and verify readback."""
    data = getattr(franka, "data", None)
    q_raw_ref = getattr(data, "joint_pos", None)
    dq_raw_ref = getattr(data, "joint_vel", None)
    if contract.strategy == InitialStateStrategy.PRESERVE_SPAWN:
        arm_ids, finger_ids = resolve_arm_and_finger_joint_ids(joint_names)
        q_flat = _array_to_flat_floats(q_raw_ref)
        dq_flat = _array_to_flat_floats(dq_raw_ref)
        q_list = [float(q_flat[i]) for i in arm_ids] if q_flat is not None else None
        dq_list = [float(dq_flat[i]) for i in arm_ids] if dq_flat is not None else None
        finger_list = [float(q_flat[i]) for i in finger_ids] if q_flat is not None else None
        return {
            "applied": False,
            "strategy": contract.strategy.value,
            "arm_joint_ids": arm_ids,
            "finger_joint_ids": finger_ids,
            "finger_positions_m": finger_list,
            "validation": validate_initial_state_snapshot(q_rad=q_list, dq_rad_s=dq_list, contract=contract),
        }

    if contract.arm_q_rad is None or contract.arm_dq_rad_s is None:
        raise ValueError(f"Strategy {contract.strategy.value} requires explicit arm_q_rad and arm_dq_rad_s.")

    q_full, dq_full, arm_ids, finger_ids = build_full_articulation_state(
        joint_names=joint_names,
        arm_q_rad=contract.arm_q_rad,
        arm_dq_rad_s=contract.arm_dq_rad_s,
        finger_q_m=contract.finger_q_m,
        finger_dq_m_s=contract.finger_dq_m_s,
    )

    writer = getattr(franka, "write_joint_state_to_sim", None)
    if not callable(writer):
        raise RuntimeError("Articulation does not expose callable write_joint_state_to_sim().")
    q_to_write = _match_articulation_tensor(q_full, q_raw_ref)
    dq_to_write = _match_articulation_tensor(dq_full, dq_raw_ref)
    writer(q_to_write, dq_to_write)

    post_data = getattr(franka, "data", None)
    q_rb_flat = _array_to_flat_floats(getattr(post_data, "joint_pos", None))
    dq_rb_flat = _array_to_flat_floats(getattr(post_data, "joint_vel", None))
    q_rb = [float(q_rb_flat[i]) for i in arm_ids] if q_rb_flat is not None else None
    dq_rb = [float(dq_rb_flat[i]) for i in arm_ids] if dq_rb_flat is not None else None
    finger_rb = [float(q_rb_flat[i]) for i in finger_ids] if q_rb_flat is not None else None
    finger_dq_rb = [float(dq_rb_flat[i]) for i in finger_ids] if dq_rb_flat is not None else None
    dq_all_rb = [float(dq_rb_flat[i]) for i in range(len(joint_names))] if dq_rb_flat is not None else None
    validation = validate_initial_state_snapshot(q_rad=q_rb, dq_rad_s=dq_rb, contract=contract)
    if finger_rb is not None and len(finger_rb) == len(contract.finger_q_m):
        finger_rb_arr = np.asarray(finger_rb, dtype=np.float64)
        finger_exp_arr = np.asarray(contract.finger_q_m, dtype=np.float32).astype(np.float64)
        if not bool(np.allclose(finger_rb_arr, finger_exp_arr, atol=contract.readback_atol, rtol=0.0)):
            validation["valid"] = False
            validation["errors"].append("initial finger positions do not match contract finger_q_m.")
    if finger_dq_rb is not None and len(finger_dq_rb) == len(contract.finger_dq_m_s):
        finger_dq_arr = np.asarray(finger_dq_rb, dtype=np.float64)
        finger_dq_exp_arr = np.asarray(contract.finger_dq_m_s, dtype=np.float32).astype(np.float64)
        if not bool(np.allclose(finger_dq_arr, finger_dq_exp_arr, atol=contract.readback_atol, rtol=0.0)):
            validation["valid"] = False
            validation["errors"].append("initial finger velocities do not match contract finger_dq_m_s.")
    elif finger_ids:
        validation["valid"] = False
        validation["errors"].append("initial finger velocities missing from readback.")
    if not validation["valid"]:
        raise RuntimeError(f"Deterministic initial-state readback failed: {validation['errors']}")

    return {
        "applied": True,
        "strategy": contract.strategy.value,
        "arm_joint_ids": arm_ids,
        "finger_joint_ids": finger_ids,
        "finger_positions_m": finger_rb,
        "finger_velocities_m_s": finger_dq_rb,
        "dq_all_rad_s": dq_all_rb,
        "state_shape": list(q_full.shape),
        "state_dtype": str(getattr(q_to_write, "dtype", q_full.dtype)),
        "vel_dtype": str(getattr(dq_to_write, "dtype", dq_full.dtype)),
        "device": str(getattr(q_to_write, "device", "cpu")),
        "validation": validation,
    }
