"""Phase 0.4.3 / 0.4.4 Safe Franka Peg-in-Hole Controller & Simulator Config Verifier.

Implements:
- Franka Panda 7-DoF joint position, velocity, and acceleration limits.
- Damped-least-squares (DLS) differential IK with explicit singularity detection.
- Explicit clipping/rejection telemetry (never silently clamps invalid targets).
- Episode-to-scene mapping and fail-closed simulator configuration verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from probe1_3d.experiment01_protocol import PhysicalContextSpec
from probe1_3d.isaac_live_scene import (
    HoleFixtureSpec,
    LivePegInHoleSceneSpec,
    PegHandAttachmentSpec,
    PegRigidBodySpec,
)
from probe1_3d.isaac_peginhole_env import PhysicsMaterialConfig
from probe1_3d.trajectory_collector import EpisodeCollectionSpec

# Nominal 7-DoF Franka Panda home posture (rad) above the hole fixture at (0.50, 0.0).
FRANKA_HOME_Q_RAD = np.array(
    [0.0, -0.569, 0.0, -2.810, 0.0, 2.241, 0.785],
    dtype=np.float32,
)
NOMINAL_HOLE_CENTER_XY = (0.50, 0.0)

# Official Franka Emika Panda 7-DoF joint limits (rad, rad/s, rad/s^2).
FRANKA_JOINT_LOWER_RAD = np.array(
    [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
    dtype=np.float32,
)
FRANKA_JOINT_UPPER_RAD = np.array(
    [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
    dtype=np.float32,
)
FRANKA_MAX_JOINT_VEL_RAD_S = np.array(
    [2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100],
    dtype=np.float32,
)
FRANKA_MAX_JOINT_ACC_RAD_S2 = np.array(
    [15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0],
    dtype=np.float32,
)


@dataclass(frozen=True)
class ControllerStepResult:
    """Auditable outcome of a single controller step."""

    q_target: np.ndarray
    task_stage: str
    operational_mode: int
    clipped: bool
    clip_reasons: Tuple[str, ...]
    rejected: bool
    rejection_reason: Optional[str]
    min_singular_value: float


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def compute_franka_7dof_fk_and_jacobian(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute approximate 7-DoF Franka Panda EE position (3,) and positional Jacobian (3, 7)."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(7)
    # Standard Franka Panda modified-DH parameters: (a, d, alpha)
    dh = (
        (0.0, 0.333, 0.0),
        (0.0, 0.0, -math.pi / 2.0),
        (0.0, 0.316, math.pi / 2.0),
        (0.0825, 0.0, math.pi / 2.0),
        (-0.0825, 0.384, -math.pi / 2.0),
        (0.0, 0.0, math.pi / 2.0),
        (0.088, 0.107, math.pi / 2.0),
    )

    def _fk(qv: np.ndarray) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        for i, (a, d, alpha) in enumerate(dh):
            R_x = _rot_x(alpha)
            R_z = _rot_z(float(qv[i]))
            T_i = np.eye(4, dtype=np.float64)
            T_i[:3, :3] = R_x @ R_z
            T_i[:3, 3] = np.array([a, 0.0, 0.0], dtype=np.float64) + R_x @ np.array([0.0, 0.0, d], dtype=np.float64)
            T = T @ T_i
        return T[:3, 3]

    p0 = _fk(q_arr)
    J = np.zeros((3, 7), dtype=np.float64)
    eps = 1e-6
    for j in range(7):
        qp = q_arr.copy()
        qp[j] += eps
        J[:, j] = (_fk(qp) - p0) / eps
    return p0.astype(np.float32), J.astype(np.float32)


def compute_dls_ik_step(
    jacobian: np.ndarray,
    dx_ee: np.ndarray,
    *,
    damping: float = 0.05,
    min_sv_threshold: float = 1e-4,
) -> Tuple[Optional[np.ndarray], float, Optional[str]]:
    """Compute damped-least-squares joint delta dq = J^T (J J^T + lambda^2 I)^-1 dx.

    Returns (dq, min_singular_value, rejection_reason). Rejects non-finite or
    singular Jacobians explicitly.
    """
    J = np.asarray(jacobian, dtype=np.float64)
    dx = np.asarray(dx_ee, dtype=np.float64).reshape(-1)
    if J.ndim != 2 or J.shape[0] != dx.shape[0] or J.shape[1] != 7:
        return None, 0.0, f"invalid_jacobian_or_dx_shape: J={J.shape}, dx={dx.shape}"
    if not bool(np.isfinite(J).all()) or not bool(np.isfinite(dx).all()):
        return None, 0.0, "non_finite_jacobian_or_dx"
    if not math.isfinite(damping) or damping <= 0.0:
        return None, 0.0, f"invalid_damping: {damping!r}"

    sv = np.linalg.svd(J, compute_uv=False)
    min_sv = float(sv.min()) if sv.size > 0 else 0.0
    if not math.isfinite(min_sv) or min_sv < min_sv_threshold:
        return None, min_sv, f"singular_jacobian: min_sv={min_sv:.6g} < {min_sv_threshold}"

    jjt = J @ J.T + (damping * damping) * np.eye(J.shape[0], dtype=np.float64)
    try:
        dq = J.T @ np.linalg.solve(jjt, dx)
    except np.linalg.LinAlgError as exc:
        return None, min_sv, f"dls_solve_failed: {exc}"
    if not bool(np.isfinite(dq).all()):
        return None, min_sv, "non_finite_dls_solution"
    return dq.astype(np.float32), min_sv, None


def episode_spec_to_scene_spec(
    ep_spec: EpisodeCollectionSpec,
    *,
    enable_cameras: bool = False,
) -> LivePegInHoleSceneSpec:
    """Convert an EpisodeCollectionSpec into a validated LivePegInHoleSceneSpec."""
    ctx = ep_spec.physical_context
    dx, dy = ctx.initial_alignment_offset_m
    hx, hy = NOMINAL_HOLE_CENTER_XY
    physics_dt = 0.002
    decimation = max(1, int(round(1.0 / (ep_spec.control_hz * physics_dt))))
    return LivePegInHoleSceneSpec(
        physics_dt=physics_dt,
        decimation=decimation,
        peg=PegRigidBodySpec(
            mass_kg=float(ctx.object_mass_kg),
            radius_m=float(ctx.peg_radius_m),
            length_m=float(ctx.peg_length_m),
            init_pos_xyz=(hx + float(dx), hy + float(dy), 0.120),
        ),
        hole=HoleFixtureSpec(
            center_xy=NOMINAL_HOLE_CENTER_XY,
            hole_radius_m=float(ctx.hole_radius_m),
        ),
        material=PhysicsMaterialConfig(
            static_friction=float(ctx.static_friction),
            dynamic_friction=float(ctx.dynamic_friction),
        ),
        peg_attachment=PegHandAttachmentSpec(
            offset_pos_m=(float(dx), float(dy), 0.1034 + 0.5 * float(ctx.peg_length_m)),
        ),
        enable_cameras=enable_cameras,
    )


def verify_effective_simulator_config(
    requested: PhysicalContextSpec,
    effective: Dict[str, Any],
    *,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Verify effective simulator parameters match requested PhysicalContextSpec.

    Fails closed (raises ValueError) if any requested physical parameter was not
    applied or differs beyond tolerance.
    """
    mismatches = []
    checks = {
        "object_mass_kg": (requested.object_mass_kg, effective.get("object_mass_kg")),
        "static_friction": (requested.static_friction, effective.get("static_friction")),
        "dynamic_friction": (requested.dynamic_friction, effective.get("dynamic_friction")),
        "peg_radius_m": (requested.peg_radius_m, effective.get("peg_radius_m")),
        "peg_length_m": (requested.peg_length_m, effective.get("peg_length_m")),
        "hole_radius_m": (requested.hole_radius_m, effective.get("hole_radius_m")),
    }
    for name, (req_val, eff_val) in checks.items():
        if eff_val is None or not math.isfinite(float(eff_val)) or abs(float(eff_val) - float(req_val)) > tol:
            mismatches.append(f"{name}: requested={req_val!r}, effective={eff_val!r}")

    eff_align = effective.get("initial_alignment_offset_m")
    if (
        not isinstance(eff_align, (list, tuple))
        or len(eff_align) != 2
        or any(
            not math.isfinite(float(eff_align[i]))
            or abs(float(eff_align[i]) - float(requested.initial_alignment_offset_m[i])) > tol
            for i in range(2)
        )
    ):
        mismatches.append(
            f"initial_alignment_offset_m: requested={requested.initial_alignment_offset_m!r}, effective={eff_align!r}"
        )

    if mismatches:
        raise ValueError("Effective simulator config mismatch: " + "; ".join(mismatches))

    return {
        "verified": True,
        "requested_hash": requested.config_hash(),
        "effective": dict(effective),
    }


class FrankaPegInHoleController:
    """Safe deterministic multi-stage controller with DLS IK & joint/vel/acc limits."""

    STAGE_TO_MODE = {
        "approach": 0,
        "alignment": 1,
        "contact": 2,
        "insertion": 3,
        "recovery": 4,
        "terminal": 4,
    }

    def __init__(
        self,
        *,
        contact_force_threshold_n: float = 0.5,
        damping: float = 0.05,
        min_sv_threshold: float = 1e-4,
    ) -> None:
        self.contact_force_threshold_n = contact_force_threshold_n
        self.damping = damping
        self.min_sv_threshold = min_sv_threshold
        self._rng = np.random.default_rng(0)
        self._recovery_steps_remaining = 0
        self._prev_dq = np.zeros((7,), dtype=np.float32)
        self._q_ref: Optional[np.ndarray] = None
        self.last_step_result: Optional[ControllerStepResult] = None

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._recovery_steps_remaining = 0
        self._prev_dq = np.zeros((7,), dtype=np.float32)
        self._q_ref = None
        self.last_step_result = None

    def compute_safe_action(
        self,
        *,
        step_idx: int,
        num_steps: int,
        q_curr: np.ndarray,
        obj_pos_m: np.ndarray,
        hole_center_xyz: Tuple[float, float, float],
        contact_force_n: Optional[np.ndarray],
        action_scale: float,
        dt_s: float = 0.01,
        jacobian: Optional[np.ndarray] = None,
    ) -> ControllerStepResult:
        """Compute bounded 7-DoF joint target via DLS IK, enforcing pos/vel/acc limits."""
        q_curr_arr = np.asarray(q_curr, dtype=np.float32).reshape(7)
        obj_arr = np.asarray(obj_pos_m, dtype=np.float32).reshape(3)
        if (
            not bool(np.isfinite(q_curr_arr).all())
            or not bool(np.isfinite(obj_arr).all())
            or not math.isfinite(action_scale)
            or action_scale < 0.0
            or not math.isfinite(dt_s)
            or dt_s <= 0.0
        ):
            res = ControllerStepResult(
                q_target=np.clip(
                    np.nan_to_num(q_curr_arr, nan=0.0),
                    FRANKA_JOINT_LOWER_RAD,
                    FRANKA_JOINT_UPPER_RAD,
                ).astype(np.float32),
                task_stage="terminal",
                operational_mode=4,
                clipped=False,
                clip_reasons=(),
                rejected=True,
                rejection_reason="non_finite_state_or_invalid_dt_scale",
                min_singular_value=0.0,
            )
            self.last_step_result = res
            return res

        hx, hy, hz = hole_center_xyz
        radial_err = float(math.hypot(float(obj_arr[0]) - hx, float(obj_arr[1]) - hy))
        force_norm = (
            float(np.linalg.norm(np.asarray(contact_force_n, dtype=np.float32)))
            if contact_force_n is not None
            else 0.0
        )
        in_contact = force_norm >= self.contact_force_threshold_n

        frac = float(step_idx) / float(max(1, num_steps - 1))
        if step_idx >= num_steps - 1:
            stage = "terminal"
        elif self._recovery_steps_remaining > 0 or (in_contact and force_norm > 25.0):
            stage = "recovery"
            if self._recovery_steps_remaining == 0:
                self._recovery_steps_remaining = 3
            else:
                self._recovery_steps_remaining -= 1
        elif in_contact and radial_err <= 0.0025:
            stage = "insertion"
        elif in_contact:
            stage = "contact"
        elif frac < 0.30:
            stage = "approach"
        else:
            stage = "alignment"

        # Desired Cartesian EE/peg delta dx_ee (m)
        dx_ee = np.zeros((3,), dtype=np.float32)
        if stage == "approach":
            dx_ee = np.array(
                [
                    np.clip((hx - float(obj_arr[0])) * 0.4, -0.004, 0.004),
                    np.clip((hy - float(obj_arr[1])) * 0.4, -0.004, 0.004),
                    -0.005 * (action_scale / 0.015 if action_scale > 0 else 1.0),
                ],
                dtype=np.float32,
            )
        elif stage == "alignment":
            dx_ee = np.array(
                [
                    np.clip((hx - float(obj_arr[0])) * 0.8, -0.005, 0.005),
                    np.clip((hy - float(obj_arr[1])) * 0.8, -0.005, 0.005),
                    -0.003 * (action_scale / 0.015 if action_scale > 0 else 1.0),
                ],
                dtype=np.float32,
            )
        elif stage in ("contact", "insertion"):
            dx_ee = np.array(
                [
                    np.clip((hx - float(obj_arr[0])) * 0.5, -0.002, 0.002),
                    np.clip((hy - float(obj_arr[1])) * 0.5, -0.002, 0.002),
                    -0.004 * (action_scale / 0.015 if action_scale > 0 else 1.0),
                ],
                dtype=np.float32,
            )
        elif stage == "recovery":
            dx_ee = np.array(
                [
                    float(self._rng.uniform(-0.003, 0.003)),
                    float(self._rng.uniform(-0.003, 0.003)),
                    0.006,
                ],
                dtype=np.float32,
            )

        if jacobian is None:
            _, J = compute_franka_7dof_fk_and_jacobian(q_curr_arr)
        else:
            J = np.asarray(jacobian, dtype=np.float32)

        dq_raw, min_sv, rej = compute_dls_ik_step(
            J, dx_ee, damping=self.damping, min_sv_threshold=self.min_sv_threshold
        )
        if dq_raw is None or rej is not None:
            res = ControllerStepResult(
                q_target=np.clip(q_curr_arr, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD).astype(np.float32),
                task_stage="terminal",
                operational_mode=4,
                clipped=False,
                clip_reasons=(),
                rejected=True,
                rejection_reason=rej or "ik_rejected",
                min_singular_value=min_sv,
            )
            self.last_step_result = res
            return res

        clip_reasons: List[str] = []
        dq_cmd = dq_raw / float(dt_s)

        # 1. Direction-preserving acceleration limit enforcement (uniform scaling)
        max_ddq = FRANKA_MAX_JOINT_ACC_RAD_S2 * float(dt_s)
        dq_diff = dq_cmd - self._prev_dq
        acc_ratios = np.abs(dq_diff) / np.maximum(max_ddq, 1e-12)
        max_acc_ratio = float(np.max(acc_ratios))
        if max_acc_ratio > 1.0:
            clip_reasons.append("joint_acceleration_limit")
            dq_cmd = self._prev_dq + dq_diff / max_acc_ratio

        # 2. Direction-preserving velocity limit enforcement (uniform scaling)
        vel_ratios = np.abs(dq_cmd) / np.maximum(FRANKA_MAX_JOINT_VEL_RAD_S, 1e-12)
        max_vel_ratio = float(np.max(vel_ratios))
        if max_vel_ratio > 1.0:
            clip_reasons.append("joint_velocity_limit")
            dq_cmd = dq_cmd / max_vel_ratio

        # Integrate reference posture with bounded lag against measured q_curr
        if self._q_ref is None:
            self._q_ref = q_curr_arr.copy()
        else:
            lag = self._q_ref - q_curr_arr
            self._q_ref = q_curr_arr + np.clip(lag, -0.10, 0.10)
        q_unclipped = self._q_ref + dq_cmd * float(dt_s)

        # 3. Joint position limit enforcement
        q_target = np.clip(q_unclipped, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD).astype(np.float32)
        if not np.allclose(q_target, q_unclipped, atol=1e-7):
            clip_reasons.append("joint_position_limit")

        self._prev_dq = ((q_target - self._q_ref) / float(dt_s)).astype(np.float32)
        self._q_ref = q_target.copy()
        res = ControllerStepResult(
            q_target=q_target,
            task_stage=stage,
            operational_mode=self.STAGE_TO_MODE[stage],
            clipped=len(clip_reasons) > 0,
            clip_reasons=tuple(clip_reasons),
            rejected=False,
            rejection_reason=None,
            min_singular_value=min_sv,
        )
        self.last_step_result = res
        return res

    def compute_action(
        self,
        *,
        step_idx: int,
        num_steps: int,
        q_curr: np.ndarray,
        obj_pos_m: np.ndarray,
        hole_center_xyz: Tuple[float, float, float],
        contact_force_n: Optional[np.ndarray],
        action_scale: float,
        dt_s: float = 0.01,
        jacobian: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, str, int]:
        """Compute next 7-DoF joint-position target; raises ValueError if rejected."""
        res = self.compute_safe_action(
            step_idx=step_idx,
            num_steps=num_steps,
            q_curr=q_curr,
            obj_pos_m=obj_pos_m,
            hole_center_xyz=hole_center_xyz,
            contact_force_n=contact_force_n,
            action_scale=action_scale,
            dt_s=dt_s,
            jacobian=jacobian,
        )
        if res.rejected:
            raise ValueError(f"Controller rejected unsafe/singular action: {res.rejection_reason}")
        return res.q_target, res.task_stage, res.operational_mode


def evaluate_episode_outcome(
    *,
    obj_pos_history: Sequence[np.ndarray],
    hole_center_xyz: Tuple[float, float, float],
    hole_depth_m: float,
    clearance_m: float,
    contact_forces: Sequence[Optional[np.ndarray]],
    contact_force_threshold_n: float = 0.5,
    peg_tip_pos_history: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[bool, str, Optional[str], Optional[str]]:
    """Determine genuine insertion success/failure strictly from physical observations.

    When `peg_tip_pos_history` is supplied, insertion depth and radial alignment are
    measured at the actual peg tip relative to the hole mouth (`hole_center_xyz`).
    """
    if not obj_pos_history:
        return False, "empty_trajectory", "no_observations", None

    hx, hy, hz = hole_center_xyz
    if peg_tip_pos_history:
        final_pos = np.asarray(peg_tip_pos_history[-1], dtype=np.float32).reshape(3)
    else:
        final_pos = np.asarray(obj_pos_history[-1], dtype=np.float32).reshape(3)
    radial_err = float(math.hypot(float(final_pos[0]) - hx, float(final_pos[1]) - hy))
    inserted_depth = hz - float(final_pos[2])

    had_contact = any(
        cf is not None and float(np.linalg.norm(np.asarray(cf, dtype=np.float32))) >= contact_force_threshold_n
        for cf in contact_forces
    )
    max_force = max(
        (
            float(np.linalg.norm(np.asarray(cf, dtype=np.float32)))
            for cf in contact_forces
            if cf is not None
        ),
        default=0.0,
    )

    inserted = radial_err <= max(clearance_m * 1.5, 0.002) and inserted_depth >= 0.4 * hole_depth_m
    if inserted:
        recovery_note = "recovered_after_high_force" if max_force > 25.0 else None
        return True, "insertion_completed", None, recovery_note
    if max_force > 25.0:
        return False, "high_contact_jam", "jam_or_excessive_force", "retraction_attempted"
    if had_contact:
        return False, "contact_without_insertion", "misaligned_contact", None
    return False, "horizon_reached_no_insertion", "missed_hole_or_no_contact", None
