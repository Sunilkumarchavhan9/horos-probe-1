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
    peg_tip_pos_m: Optional[Tuple[float, float, float]] = None
    radial_alignment_error_m: Optional[float] = None
    coarse_alignment_threshold_m: float = 0.004
    fine_alignment_threshold_m: float = 0.0002925
    available_radial_clearance_m: float = 0.00045
    descent_gate_active: bool = True
    descent_gate_reason: str = ""
    controller_state: str = ""
    commanded_cartesian_delta_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    insertion_allowed: bool = False
    peg_tip_velocity_m_s: Optional[Tuple[float, float, float]] = None
    xy_position_error_m: Optional[Tuple[float, float]] = None
    xy_velocity_command_m_s: Tuple[float, float] = (0.0, 0.0)
    xy_acceleration_command_m_s2: Tuple[float, float] = (0.0, 0.0)
    xy_speed_limit_m_s: float = 0.20
    xy_acceleration_limit_m_s2: float = 1.20
    q_ref_lag_max_rad: float = 0.0
    xy_damping_active: bool = False
    q_current: Optional[Tuple[float, ...]] = None
    q_target_minus_q_current: Optional[Tuple[float, ...]] = None
    filtered_peg_tip_velocity_xy_m_s: Optional[Tuple[float, float]] = None
    desired_xy_velocity_m_s: Optional[Tuple[float, float]] = None
    prev_commanded_xy_velocity_m_s: Optional[Tuple[float, float]] = None
    dz_hover_m: float = 0.0
    joint_acc_clipped: bool = False
    q_ref_before_decay: Optional[Tuple[float, ...]] = None
    q_ref_after_decay: Optional[Tuple[float, ...]] = None
    q_ref_decay_active: bool = False
    q_ref_decay_factor_applied: float = 1.0
    q_ref_decay_reason: str = "inactive"


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


DEFAULT_PEG_TIP_OFFSET_LOCAL_M: Tuple[float, float, float] = (0.0, 0.0, 0.1634)


def _skew(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]],
        dtype=np.float64,
    )


def _franka_7dof_kinematics(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute link8 pose (4,4), link8 linear J (3,7), and link8 angular J (3,7)."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(7)
    dh = (
        (0.0, 0.333, 0.0),
        (0.0, 0.0, -math.pi / 2.0),
        (0.0, 0.316, math.pi / 2.0),
        (0.0825, 0.0, math.pi / 2.0),
        (-0.0825, 0.384, -math.pi / 2.0),
        (0.0, 0.0, math.pi / 2.0),
        (0.088, 0.107, math.pi / 2.0),
    )
    T = np.eye(4, dtype=np.float64)
    joint_origins: List[np.ndarray] = []
    joint_axes: List[np.ndarray] = []
    for i, (a, d, alpha) in enumerate(dh):
        R_x = _rot_x(alpha)
        R_z = _rot_z(float(q_arr[i]))
        T_pre = np.eye(4, dtype=np.float64)
        T_pre[:3, :3] = R_x
        T_pre[:3, 3] = np.array([a, 0.0, 0.0], dtype=np.float64) + R_x @ np.array([0.0, 0.0, d], dtype=np.float64)
        T_joint = T @ T_pre
        joint_origins.append(T_joint[:3, 3].copy())
        joint_axes.append(T_joint[:3, 2].copy())
        T_rot = np.eye(4, dtype=np.float64)
        T_rot[:3, :3] = R_z
        T = T_joint @ T_rot

    p_link8 = T[:3, 3].copy()
    J_v = np.zeros((3, 7), dtype=np.float64)
    J_w = np.zeros((3, 7), dtype=np.float64)
    for j in range(7):
        J_v[:, j] = np.cross(joint_axes[j], p_link8 - joint_origins[j])
        J_w[:, j] = joint_axes[j]
    return T, p_link8, J_v, J_w


def compute_franka_7dof_fk_and_jacobian(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 7-DoF Franka Panda link8/hand position (3,) and positional Jacobian (3, 7)."""
    _, p_link8, J_v, _ = _franka_7dof_kinematics(q)
    return p_link8.astype(np.float32), J_v.astype(np.float32)


def compute_franka_7dof_peg_tip_fk_and_jacobian(
    q: np.ndarray,
    *,
    tip_offset_local_m: Tuple[float, float, float] = DEFAULT_PEG_TIP_OFFSET_LOCAL_M,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 7-DoF Franka Panda peg-tip position (3,) and analytical peg-tip Jacobian (3, 7).

    Uses rigid-body spatial transformation:
        r_world = R_link8 @ tip_offset_local_m
        p_tip = p_link8 + r_world
        J_tip_v = J_link8_v - skew(r_world) @ J_link8_w
    """
    T_link8, _, J_link8_v, J_link8_w = _franka_7dof_kinematics(q)
    r_local = np.asarray(tip_offset_local_m, dtype=np.float64).reshape(3)
    r_world = T_link8[:3, :3] @ r_local
    p_tip = T_link8[:3, 3] + r_world
    J_tip = J_link8_v - _skew(r_world) @ J_link8_w
    return p_tip.astype(np.float32), J_tip.astype(np.float32)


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
        coarse_alignment_threshold_m: float = 0.004,
        hover_clearance_m: float = 0.008,
        hover_band_m: float = 0.002,
        peg_radius_m: float = 0.010,
        hole_radius_m: float = 0.01045,
        fine_alignment_clearance_fraction: float = 0.65,
        kp_xy_vel_s1: float = 7.5,
        kv_xy_damp: float = 0.35,
        nullspace_posture_gain_s1: float = 1.5,
        xy_speed_limit_m_s: float = 0.22,
        xy_acceleration_limit_m_s2: float = 3.5,
        xy_step_limit_m: float = 0.0025,
        velocity_ema_alpha: float = 0.6,
        q_ref_lag_limit_rad: float = 0.03,
        q_ref_braking_decay: float = 0.80,
        tip_offset_local_m: Tuple[float, float, float] = DEFAULT_PEG_TIP_OFFSET_LOCAL_M,
        enable_sign_aware_braking: bool = True,
        hover_max_lateral_speed_m_s: Optional[float] = 0.03,
    ) -> None:
        self.contact_force_threshold_n = contact_force_threshold_n
        self.damping = damping
        self.min_sv_threshold = min_sv_threshold
        self.coarse_alignment_threshold_m = float(coarse_alignment_threshold_m)
        self.hover_clearance_m = float(hover_clearance_m)
        self.hover_band_m = float(hover_band_m)
        self.peg_radius_m = float(peg_radius_m)
        self.hole_radius_m = float(hole_radius_m)
        self.fine_alignment_clearance_fraction = float(fine_alignment_clearance_fraction)
        self.kp_xy_vel_s1 = float(kp_xy_vel_s1)
        self.kv_xy_damp = float(kv_xy_damp)
        self.nullspace_posture_gain_s1 = float(nullspace_posture_gain_s1)
        self.xy_speed_limit_m_s = float(xy_speed_limit_m_s)
        self.xy_acceleration_limit_m_s2 = float(xy_acceleration_limit_m_s2)
        self.xy_step_limit_m = float(xy_step_limit_m)
        self.velocity_ema_alpha = float(velocity_ema_alpha)
        self.q_ref_lag_limit_rad = float(q_ref_lag_limit_rad)
        self.q_ref_braking_decay = float(q_ref_braking_decay)
        self.enable_sign_aware_braking = bool(enable_sign_aware_braking)
        self.hover_max_lateral_speed_m_s = (
            None if hover_max_lateral_speed_m_s is None else float(hover_max_lateral_speed_m_s)
        )
        self.tip_offset_local_m: Tuple[float, float, float] = (
            float(tip_offset_local_m[0]),
            float(tip_offset_local_m[1]),
            float(tip_offset_local_m[2]),
        )
        self.available_radial_clearance_m = max(0.0, self.hole_radius_m - self.peg_radius_m)
        self.fine_alignment_threshold_m = (
            self.available_radial_clearance_m * self.fine_alignment_clearance_fraction
        )
        self._rng = np.random.default_rng(0)
        self._recovery_steps_remaining = 0
        self._prev_dq = np.zeros((7,), dtype=np.float32)
        self._q_ref: Optional[np.ndarray] = None
        self._vel_ema: Optional[np.ndarray] = None
        self._prev_v_cmd_xy: Optional[np.ndarray] = None
        self._hover_descending: bool = False
        self._last_v_des_xy: Optional[Tuple[float, float]] = None
        self._last_v_base_xy: Optional[Tuple[float, float]] = None
        self.last_step_result: Optional[ControllerStepResult] = None

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._recovery_steps_remaining = 0
        self._prev_dq = np.zeros((7,), dtype=np.float32)
        self._q_ref = None
        self._vel_ema = None
        self._prev_v_cmd_xy = None
        self._hover_descending = False
        self._last_v_des_xy = None
        self._last_v_base_xy = None
        self.last_step_result = None

    def _compute_damped_xy_command(
        self,
        pos_err_xy: np.ndarray,
        vel_xy: np.ndarray,
        *,
        dt_s: float,
        scale_ratio: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Velocity-servo XY controller with damping and vector-norm accel/speed/step limits.

        Control law:
            v_des = kp_xy_vel_s1 * pos_err_xy - kv_xy_damp * vel_xy
            a_cmd = (v_des - vel_xy) / dt_s   (vector-norm limited to xy_acceleration_limit_m_s2)
        where kp_xy_vel_s1 has units [1/s] and kv_xy_damp is dimensionless.
        """
        v_des = self.kp_xy_vel_s1 * pos_err_xy - self.kv_xy_damp * vel_xy
        v_limit = self.xy_speed_limit_m_s * max(0.25, float(scale_ratio))
        v_des_norm = float(np.linalg.norm(v_des))
        if v_des_norm > v_limit > 0.0:
            v_des = v_des * (v_limit / v_des_norm)

        v_base = (
            self._prev_v_cmd_xy
            if (self.enable_sign_aware_braking and self._prev_v_cmd_xy is not None)
            else vel_xy
        )
        self._last_v_des_xy = (round(float(v_des[0]), 6), round(float(v_des[1]), 6))
        self._last_v_base_xy = (round(float(v_base[0]), 6), round(float(v_base[1]), 6))
        a_cmd = (v_des - v_base) / float(dt_s)
        a_norm = float(np.linalg.norm(a_cmd))
        if a_norm > self.xy_acceleration_limit_m_s2 > 0.0:
            a_cmd = a_cmd * (self.xy_acceleration_limit_m_s2 / a_norm)
            v_cmd = v_base + a_cmd * float(dt_s)
        else:
            v_cmd = v_des

        if self.enable_sign_aware_braking:
            v_cmd = v_cmd.copy()
            for ax in range(2):
                # Do not allow bounded braking to flip sign away from target or grow away from target
                if pos_err_xy[ax] != 0.0 and (v_cmd[ax] * pos_err_xy[ax] < 0.0):
                    if v_base[ax] * pos_err_xy[ax] >= 0.0:
                        v_cmd[ax] = 0.0
                    elif abs(v_cmd[ax]) > abs(v_base[ax]):
                        v_cmd[ax] = v_base[ax]
                if abs(v_cmd[ax]) < 1e-4 and abs(v_des[ax]) < 1e-4:
                    v_cmd[ax] = 0.0
            a_cmd = (v_cmd - v_base) / float(dt_s)

        # Ensure v_cmd also respects speed & step limits
        v_norm = float(np.linalg.norm(v_cmd))
        if v_norm > v_limit > 0.0:
            v_cmd = v_cmd * (v_limit / v_norm)

        dx_xy = v_cmd * float(dt_s)
        dx_norm = float(np.linalg.norm(dx_xy))
        if dx_norm > self.xy_step_limit_m > 0.0:
            dx_xy = dx_xy * (self.xy_step_limit_m / dx_norm)
            v_cmd = dx_xy / float(dt_s)
        self._prev_v_cmd_xy = v_cmd.astype(np.float32).copy()
        return dx_xy.astype(np.float32), v_cmd.astype(np.float32), a_cmd.astype(np.float32)

    def compute_safe_action(
        self,
        *,
        step_idx: int,
        num_steps: int,
        q_curr: np.ndarray,
        hole_center_xyz: Tuple[float, float, float],
        contact_force_n: Optional[np.ndarray],
        action_scale: float,
        dt_s: float = 0.01,
        jacobian: Optional[np.ndarray] = None,
        peg_tip_pos_m: Optional[np.ndarray] = None,
        peg_tip_velocity_m_s: Optional[np.ndarray] = None,
        obj_pos_m: Optional[np.ndarray] = None,  # deprecated legacy arg; never used as peg-tip fallback
        contact_sensor_valid: bool = True,
        peg_radius_m: Optional[float] = None,
        hole_radius_m: Optional[float] = None,
    ) -> ControllerStepResult:
        """Compute bounded 7-DoF joint target via geometry-gated DLS IK, enforcing pos/vel/acc limits.

        Requires explicit `peg_tip_pos_m` (never silently falls back to peg-center `obj_pos_m`).
        """
        _ = obj_pos_m  # explicitly unused; retained only to avoid silent TypeError before fail-closed check
        q_curr_arr = np.asarray(q_curr, dtype=np.float32).reshape(7)
        eff_peg_r = self.peg_radius_m if peg_radius_m is None else float(peg_radius_m)
        eff_hole_r = self.hole_radius_m if hole_radius_m is None else float(hole_radius_m)
        avail_clearance = max(0.0, eff_hole_r - eff_peg_r)
        fine_thresh = avail_clearance * self.fine_alignment_clearance_fraction
        coarse_thresh = self.coarse_alignment_threshold_m

        if peg_tip_pos_m is None:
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
                rejection_reason="missing_peg_tip_geometry",
                min_singular_value=0.0,
                peg_tip_pos_m=None,
                radial_alignment_error_m=None,
                coarse_alignment_threshold_m=coarse_thresh,
                fine_alignment_threshold_m=fine_thresh,
                available_radial_clearance_m=avail_clearance,
                descent_gate_active=True,
                descent_gate_reason="missing_peg_tip_geometry",
                controller_state="FAIL_CLOSED",
                commanded_cartesian_delta_m=(0.0, 0.0, 0.0),
                insertion_allowed=False,
            )
            self.last_step_result = res
            return res

        tip_arr = np.asarray(peg_tip_pos_m, dtype=np.float32).reshape(3)
        if (
            not bool(np.isfinite(q_curr_arr).all())
            or not bool(np.isfinite(tip_arr).all())
            or not math.isfinite(action_scale)
            or action_scale < 0.0
            or not math.isfinite(dt_s)
            or dt_s <= 0.0
            or avail_clearance <= 0.0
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
                rejection_reason="non_finite_state_or_invalid_geometry",
                min_singular_value=0.0,
                peg_tip_pos_m=(float(tip_arr[0]), float(tip_arr[1]), float(tip_arr[2]))
                if bool(np.isfinite(tip_arr).all())
                else None,
                radial_alignment_error_m=None,
                coarse_alignment_threshold_m=coarse_thresh,
                fine_alignment_threshold_m=fine_thresh,
                available_radial_clearance_m=avail_clearance,
                descent_gate_active=True,
                descent_gate_reason="non_finite_state_or_invalid_geometry",
                controller_state="FAIL_CLOSED",
                commanded_cartesian_delta_m=(0.0, 0.0, 0.0),
                insertion_allowed=False,
            )
            self.last_step_result = res
            return res

        if peg_tip_velocity_m_s is None:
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
                rejection_reason="missing_peg_tip_velocity",
                min_singular_value=0.0,
                peg_tip_pos_m=(float(tip_arr[0]), float(tip_arr[1]), float(tip_arr[2]))
                if bool(np.isfinite(tip_arr).all())
                else None,
                radial_alignment_error_m=None,
                coarse_alignment_threshold_m=coarse_thresh,
                fine_alignment_threshold_m=fine_thresh,
                available_radial_clearance_m=avail_clearance,
                descent_gate_active=True,
                descent_gate_reason="missing_peg_tip_velocity",
                controller_state="FAIL_CLOSED",
                commanded_cartesian_delta_m=(0.0, 0.0, 0.0),
                insertion_allowed=False,
                xy_speed_limit_m_s=self.xy_speed_limit_m_s,
                xy_acceleration_limit_m_s2=self.xy_acceleration_limit_m_s2,
            )
            self.last_step_result = res
            return res

        vel_raw = np.asarray(peg_tip_velocity_m_s, dtype=np.float32)
        if vel_raw.ndim != 1 or vel_raw.shape[0] != 3 or not bool(np.isfinite(vel_raw).all()):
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
                rejection_reason="invalid_or_non_finite_peg_tip_velocity",
                min_singular_value=0.0,
                peg_tip_pos_m=(float(tip_arr[0]), float(tip_arr[1]), float(tip_arr[2]))
                if bool(np.isfinite(tip_arr).all())
                else None,
                radial_alignment_error_m=None,
                coarse_alignment_threshold_m=coarse_thresh,
                fine_alignment_threshold_m=fine_thresh,
                available_radial_clearance_m=avail_clearance,
                descent_gate_active=True,
                descent_gate_reason="invalid_or_non_finite_peg_tip_velocity",
                controller_state="FAIL_CLOSED",
                commanded_cartesian_delta_m=(0.0, 0.0, 0.0),
                insertion_allowed=False,
                xy_speed_limit_m_s=self.xy_speed_limit_m_s,
                xy_acceleration_limit_m_s2=self.xy_acceleration_limit_m_s2,
            )
            self.last_step_result = res
            return res

        if self._vel_ema is None or self.velocity_ema_alpha >= 1.0:
            self._vel_ema = vel_raw.copy()
        else:
            a_ema = max(0.05, min(1.0, self.velocity_ema_alpha))
            self._vel_ema = (a_ema * vel_raw + (1.0 - a_ema) * self._vel_ema).astype(np.float32)
        hx, hy, hz = hole_center_xyz
        vel_filt = self._vel_ema
        pos_err_xy = np.array([hx - float(tip_arr[0]), hy - float(tip_arr[1])], dtype=np.float32)
        vel_xy = vel_filt[:2]
        radial_err = float(math.hypot(float(tip_arr[0]) - hx, float(tip_arr[1]) - hy))
        sensor_valid = False
        force_norm = 0.0
        if contact_sensor_valid and contact_force_n is not None:
            cf_arr = np.asarray(contact_force_n, dtype=np.float32)
            if cf_arr.ndim == 1 and cf_arr.shape[0] == 3 and bool(np.isfinite(cf_arr).all()):
                sensor_valid = True
                force_norm = float(np.linalg.norm(cf_arr))
        in_contact = sensor_valid and (force_norm >= self.contact_force_threshold_n)
        hover_z = float(hz) + self.hover_clearance_m
        below_hole_mouth = float(tip_arr[2]) < float(hz) - 0.001
        at_or_below_hover = float(tip_arr[2]) <= hover_z + self.hover_band_m
        coarse_aligned = radial_err <= coarse_thresh
        fine_aligned = radial_err <= fine_thresh
        scale_ratio = action_scale / 0.015 if action_scale > 0 else 1.0

        dx_ee = np.zeros((3,), dtype=np.float32)
        v_xy_cmd = np.zeros((2,), dtype=np.float32)
        a_xy_cmd = np.zeros((2,), dtype=np.float32)
        dz_hover = 0.0
        xy_damping_active = False
        self._last_v_des_xy = None
        self._last_v_base_xy = None
        descent_gate_active = True
        descent_gate_reason = ""
        controller_state = ""
        insertion_allowed = False

        if step_idx >= num_steps - 1:
            stage = "terminal"
            controller_state = "TERMINAL"
            descent_gate_reason = "episode_terminal_step"
        elif self._recovery_steps_remaining > 0 or (in_contact and force_norm > 25.0):
            stage = "recovery"
            controller_state = "RECOVERY"
            descent_gate_reason = "excessive_contact_force_recovery"
            if self._recovery_steps_remaining == 0:
                self._recovery_steps_remaining = 3
            else:
                self._recovery_steps_remaining -= 1
            dx_ee = np.array(
                [
                    float(self._rng.uniform(-0.002, 0.002)),
                    float(self._rng.uniform(-0.002, 0.002)),
                    0.006,
                ],
                dtype=np.float32,
            )
        elif below_hole_mouth and not fine_aligned:
            stage = "alignment"
            controller_state = "RETRACT_MISALIGNED"
            descent_gate_reason = "peg_below_hole_entrance_and_misaligned"
            dx_ee = np.array(
                [
                    np.clip((hx - float(tip_arr[0])) * 0.8, -0.004, 0.004),
                    np.clip((hy - float(tip_arr[1])) * 0.8, -0.004, 0.004),
                    0.005,
                ],
                dtype=np.float32,
            )
        elif in_contact and not fine_aligned:
            stage = "contact"
            controller_state = "CONTACT_MISALIGNED"
            descent_gate_reason = "contact_outside_insertion_tolerance"
            dz_ret = 0.0 if float(tip_arr[2]) >= float(hz) else 0.004
            dx_ee = np.array(
                [
                    np.clip((hx - float(tip_arr[0])) * 0.6, -0.003, 0.003),
                    np.clip((hy - float(tip_arr[1])) * 0.6, -0.003, 0.003),
                    dz_ret,
                ],
                dtype=np.float32,
            )
        elif fine_aligned and sensor_valid and at_or_below_hover:
            stage = "insertion"
            controller_state = "INSERTION"
            descent_gate_active = False
            descent_gate_reason = "fine_aligned_at_hover_and_sensor_valid"
            insertion_allowed = True
            dx_ee = np.array(
                [
                    np.clip((hx - float(tip_arr[0])) * 0.8, -0.002, 0.002),
                    np.clip((hy - float(tip_arr[1])) * 0.8, -0.002, 0.002),
                    -0.003 * scale_ratio,
                ],
                dtype=np.float32,
            )
        elif not coarse_aligned:
            stage = "approach"
            controller_state = "XY_APPROACH"
            descent_gate_reason = "radial_err_exceeds_coarse_threshold"
            dx_xy, v_xy_cmd, a_xy_cmd = self._compute_damped_xy_command(
                pos_err_xy, vel_xy, dt_s=dt_s, scale_ratio=scale_ratio
            )
            xy_damping_active = True
            dx_ee = np.array([dx_xy[0], dx_xy[1], 0.0], dtype=np.float32)
        elif float(tip_arr[2]) > hover_z + self.hover_band_m:
            stage = "alignment"
            controller_state = "SAFE_HOVER"
            lat_speed = float(np.linalg.norm(vel_xy))
            if self.hover_max_lateral_speed_m_s is None:
                allow_hover_descent = True
            else:
                hyst = 0.005
                if self._hover_descending:
                    allow_hover_descent = lat_speed <= (self.hover_max_lateral_speed_m_s + hyst)
                else:
                    allow_hover_descent = lat_speed <= self.hover_max_lateral_speed_m_s
                self._hover_descending = allow_hover_descent
            if allow_hover_descent:
                descent_gate_reason = "descending_to_safe_hover_plane_only"
                dz_hover = -min(0.004 * scale_ratio, max(0.0, float(tip_arr[2]) - hover_z))
            else:
                descent_gate_reason = "holding_altitude_for_lateral_speed_gate"
                dz_hover = 0.0
            dx_xy, v_xy_cmd, a_xy_cmd = self._compute_damped_xy_command(
                pos_err_xy, vel_xy, dt_s=dt_s, scale_ratio=scale_ratio
            )
            xy_damping_active = True
            dx_ee = np.array([dx_xy[0], dx_xy[1], dz_hover], dtype=np.float32)
        else:
            stage = "alignment"
            controller_state = "FINE_ALIGNMENT"
            descent_gate_reason = (
                "contact_sensor_invalid" if not sensor_valid else "holding_hover_for_fine_alignment"
            )
            dx_xy, v_xy_cmd, a_xy_cmd = self._compute_damped_xy_command(
                pos_err_xy, vel_xy, dt_s=dt_s, scale_ratio=scale_ratio
            )
            xy_damping_active = True
            dx_ee = np.array([dx_xy[0], dx_xy[1], 0.0], dtype=np.float32)

        if jacobian is None:
            _, J = compute_franka_7dof_peg_tip_fk_and_jacobian(
                q_curr_arr, tip_offset_local_m=self.tip_offset_local_m
            )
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

        if self.nullspace_posture_gain_s1 > 0.0 and controller_state != "TERMINAL":
            j_pinv = np.linalg.pinv(J.astype(np.float64), rcond=1e-4)
            null_proj = np.eye(7, dtype=np.float64) - j_pinv @ J.astype(np.float64)
            dq_null = null_proj @ (
                self.nullspace_posture_gain_s1
                * (FRANKA_HOME_Q_RAD.astype(np.float64) - q_curr_arr.astype(np.float64))
                * float(dt_s)
            )
            dq_raw = (dq_raw.astype(np.float64) + dq_null).astype(np.float32)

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
        q_ref_decay_active = False
        q_ref_decay_factor_applied = 1.0
        q_ref_decay_reason = "inactive"
        if self._q_ref is None:
            self._q_ref = q_curr_arr.copy()
            q_ref_before_decay = self._q_ref.copy()
            q_ref_after_decay = self._q_ref.copy()
            q_ref_lag_max = 0.0
            q_ref_decay_reason = "first_step_init"
        else:
            lag = self._q_ref - q_curr_arr
            q_ref_before_decay = self._q_ref.copy()
            if xy_damping_active and 0.0 < self.q_ref_braking_decay < 1.0:
                vs_n = float(np.linalg.norm(vel_xy))
                vc_n = float(np.linalg.norm(v_xy_cmd))
                in_braking_zone = radial_err <= 0.035
                dot_cond = float(np.dot(v_xy_cmd, vel_xy)) < 0.8 * vs_n * vs_n
                mag_cond = vc_n < 0.8 * vs_n
                if not in_braking_zone:
                    q_ref_decay_reason = "outside_braking_zone"
                elif vs_n <= 0.005:
                    q_ref_decay_reason = "low_speed"
                elif dot_cond or mag_cond:
                    lag = lag * self.q_ref_braking_decay
                    q_ref_decay_active = True
                    q_ref_decay_factor_applied = float(self.q_ref_braking_decay)
                    q_ref_decay_reason = "near_target_braking_mag" if mag_cond else "near_target_braking_dot"
                else:
                    q_ref_decay_reason = "not_braking"
            else:
                q_ref_decay_reason = "xy_damping_inactive" if not xy_damping_active else "decay_disabled"
            self._q_ref = q_curr_arr + np.clip(lag, -self.q_ref_lag_limit_rad, self.q_ref_lag_limit_rad)
            q_ref_after_decay = self._q_ref.copy()
            q_ref_lag_max = float(np.max(np.abs(self._q_ref - q_curr_arr)))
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
            peg_tip_pos_m=(round(float(tip_arr[0]), 6), round(float(tip_arr[1]), 6), round(float(tip_arr[2]), 6)),
            radial_alignment_error_m=round(radial_err, 6),
            coarse_alignment_threshold_m=coarse_thresh,
            fine_alignment_threshold_m=fine_thresh,
            available_radial_clearance_m=avail_clearance,
            descent_gate_active=descent_gate_active,
            descent_gate_reason=descent_gate_reason,
            controller_state=controller_state,
            commanded_cartesian_delta_m=(round(float(dx_ee[0]), 6), round(float(dx_ee[1]), 6), round(float(dx_ee[2]), 6)),
            insertion_allowed=insertion_allowed,
            peg_tip_velocity_m_s=(round(float(vel_raw[0]), 6), round(float(vel_raw[1]), 6), round(float(vel_raw[2]), 6)),
            xy_position_error_m=(round(float(pos_err_xy[0]), 6), round(float(pos_err_xy[1]), 6)),
            xy_velocity_command_m_s=(round(float(v_xy_cmd[0]), 6), round(float(v_xy_cmd[1]), 6)),
            xy_acceleration_command_m_s2=(round(float(a_xy_cmd[0]), 6), round(float(a_xy_cmd[1]), 6)),
            xy_speed_limit_m_s=self.xy_speed_limit_m_s,
            xy_acceleration_limit_m_s2=self.xy_acceleration_limit_m_s2,
            q_ref_lag_max_rad=round(q_ref_lag_max, 6),
            xy_damping_active=xy_damping_active,
            q_current=tuple(round(float(v), 6) for v in q_curr_arr),
            q_target_minus_q_current=tuple(round(float(v), 6) for v in (q_target - q_curr_arr)),
            filtered_peg_tip_velocity_xy_m_s=(round(float(vel_xy[0]), 6), round(float(vel_xy[1]), 6)),
            desired_xy_velocity_m_s=self._last_v_des_xy,
            prev_commanded_xy_velocity_m_s=self._last_v_base_xy,
            dz_hover_m=round(float(dz_hover), 6),
            joint_acc_clipped=("joint_acceleration_limit" in clip_reasons),
            q_ref_before_decay=tuple(round(float(v), 6) for v in q_ref_before_decay),
            q_ref_after_decay=tuple(round(float(v), 6) for v in q_ref_after_decay),
            q_ref_decay_active=q_ref_decay_active,
            q_ref_decay_factor_applied=round(q_ref_decay_factor_applied, 6),
            q_ref_decay_reason=q_ref_decay_reason,
        )
        self.last_step_result = res
        return res

    def compute_action(
        self,
        *,
        step_idx: int,
        num_steps: int,
        q_curr: np.ndarray,
        hole_center_xyz: Tuple[float, float, float],
        contact_force_n: Optional[np.ndarray],
        action_scale: float,
        dt_s: float = 0.01,
        jacobian: Optional[np.ndarray] = None,
        peg_tip_pos_m: Optional[np.ndarray] = None,
        peg_tip_velocity_m_s: Optional[np.ndarray] = None,
        obj_pos_m: Optional[np.ndarray] = None,
        contact_sensor_valid: bool = True,
    ) -> Tuple[np.ndarray, str, int]:
        """Compute next 7-DoF joint-position target; raises ValueError if rejected."""
        res = self.compute_safe_action(
            step_idx=step_idx,
            num_steps=num_steps,
            q_curr=q_curr,
            peg_tip_pos_m=peg_tip_pos_m,
            peg_tip_velocity_m_s=peg_tip_velocity_m_s,
            obj_pos_m=obj_pos_m,
            hole_center_xyz=hole_center_xyz,
            contact_force_n=contact_force_n,
            action_scale=action_scale,
            dt_s=dt_s,
            jacobian=jacobian,
            contact_sensor_valid=contact_sensor_valid,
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

    inserted = radial_err <= max(float(clearance_m), 1e-4) and inserted_depth >= 0.4 * hole_depth_m
    if inserted:
        recovery_note = "recovered_after_high_force" if max_force > 25.0 else None
        return True, "insertion_completed", None, recovery_note
    if max_force > 25.0:
        return False, "high_contact_jam", "jam_or_excessive_force", "retraction_attempted"
    if had_contact:
        return False, "contact_without_insertion", "misaligned_contact", None
    return False, "horizon_reached_no_insertion", "missed_hole_or_no_contact", None
