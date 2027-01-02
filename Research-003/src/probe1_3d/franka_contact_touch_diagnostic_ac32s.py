"""Phase 2.3AC.32S (Hardened in AC.33R1) — Timestep-Invariant Controlled Contact-Touch Controller.

AC.33R1 remediates three independent audit defects:
- AC33R-D1: Removed ALL hard-coded numerical defaults for the 14 owner-controlled
  engineering parameters. Direct construction without explicit validated values
  now fails closed with ``TypeError`` / ``ValueError``.
- AC33R-D2: ``expected_substeps_per_control`` is required at construction and
  ``substep_force_norms_n`` is required on every ``step()`` call. Missing, wrong-
  length, non-finite, or negative physics-rate samples abort immediately with zero
  fallback to control-rate force readings.
- AC33R-D3: Peg-orientation gating (``peg_quat_wxyz`` shape, finiteness, unit
  normalization, and downward-pointing check in world frame) is enforced directly
  inside ``step()`` before any descent or motion command is returned.

Does NOT modify V1, V2, V2.1, or AC.32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    DEFAULT_PEG_TIP_OFFSET_LOCAL_M,
    FRANKA_HOME_Q_RAD,
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
    FRANKA_MAX_JOINT_ACC_RAD_S2,
    FRANKA_MAX_JOINT_VEL_RAD_S,
    compute_dls_ik_step,
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)

CONTROLLER_AC32S_VERSION = "probe1_contact_touch_diagnostic_ac32s_v1.0"

STAGE_APPROACH = "APPROACH"
STAGE_ALIGNMENT = "ALIGNMENT"
STAGE_CONTROLLED_DESCENT = "CONTROLLED_DESCENT"
STAGE_CONTACT_DETECTION = "CONTACT_DETECTION"
STAGE_CONTACT_HOLD = "CONTACT_HOLD"
STAGE_SAFE_RETRACTION = "SAFE_RETRACTION"
STAGE_COMPLETE = "COMPLETE"
STAGE_ABORT = "ABORT"

STAGE_TO_MODE: Dict[str, int] = {
    STAGE_APPROACH: 0,
    STAGE_ALIGNMENT: 1,
    STAGE_CONTROLLED_DESCENT: 2,
    STAGE_CONTACT_DETECTION: 2,
    STAGE_CONTACT_HOLD: 2,
    STAGE_SAFE_RETRACTION: 4,
    STAGE_COMPLETE: 4,
    STAGE_ABORT: 4,
}

# Unit-quaternion tolerance derived from float32/float64 representation checks.
QUAT_NORM_TOLERANCE = 1e-3

AC32S_PARAMETER_APPROVAL_STATUS: Dict[str, str] = {
    "contact_force_threshold_n": "REQUIRES_ENGINEERING_APPROVAL",
    "abort_force_threshold_n": "REQUIRES_ENGINEERING_APPROVAL",
    "descent_velocity_m_s": "REQUIRES_ENGINEERING_APPROVAL",
    "max_descent_velocity_m_s": "REQUIRES_ENGINEERING_APPROVAL",
    "descent_acceleration_limit_m_s2": "REQUIRES_ENGINEERING_APPROVAL",
    "descent_step_limit_m": "REQUIRES_ENGINEERING_APPROVAL",
    "max_descent_duration_s": "REQUIRES_ENGINEERING_APPROVAL",
    "max_descent_steps": "REQUIRES_ENGINEERING_APPROVAL",
    "contact_hold_duration_s": "REQUIRES_ENGINEERING_APPROVAL",
    "retract_velocity_m_s": "REQUIRES_ENGINEERING_APPROVAL",
    "retract_clearance_m": "REQUIRES_ENGINEERING_APPROVAL",
    "max_below_rim_m": "REQUIRES_ENGINEERING_APPROVAL",
    "descent_requires_fine_alignment": "REQUIRES_ENGINEERING_APPROVAL",
    "max_dt_jump_ratio": "REQUIRES_ENGINEERING_APPROVAL",
    "expected_substeps_per_control": "CONFIG_VERIFIED_500HZ_OVER_100HZ",
    "peg_radius_m": "GEOMETRY_VERIFIED_FROM_V2_1",
    "hole_radius_m": "GEOMETRY_VERIFIED_FROM_V2_1",
}


def _require_positive_float(name: str, val: object) -> float:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be an explicit finite positive number, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return f


def _require_nonneg_float(name: str, val: object) -> float:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be an explicit finite non-negative number, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def _require_positive_int(name: str, val: object) -> int:
    if val is None or isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{name} must be an explicit integer >= 1, got {val!r}")
    return int(val)


def _require_bool(name: str, val: object) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be an explicit bool, got {val!r}")
    return val


def validate_peg_quat_wxyz_downward(
    peg_quat_wxyz: Optional[Sequence[float]],
    *,
    norm_tolerance: float = QUAT_NORM_TOLERANCE,
) -> Tuple[bool, Optional[str]]:
    """Validate peg orientation quaternion (w, x, y, z) and downward +Z world alignment."""
    if peg_quat_wxyz is None:
        return False, "missing_peg_orientation"
    if isinstance(peg_quat_wxyz, (str, bytes, dict)):
        return False, "invalid_peg_orientation_representation"
    try:
        vals = list(peg_quat_wxyz)
    except TypeError:
        return False, "invalid_peg_orientation_representation"
    if len(vals) != 4:
        return False, f"invalid_peg_orientation_length:{len(vals)}"
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return False, "non_finite_peg_orientation"
    w, x, y, z = float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if abs(norm - 1.0) > norm_tolerance:
        return False, f"invalid_quaternion_norm:{norm:.6f}"
    # World-frame z-component of local +Z axis = 1 - 2*(x^2 + y^2).
    # Consistent with isaac_live_scene / AC.31 `peg_pointing_down_in_world` convention.
    axis_z_world = 1.0 - 2.0 * (x * x + y * y)
    if axis_z_world >= 0.0:
        return False, f"peg_not_pointing_down:axis_z_world={axis_z_world:.6f}"
    return True, None


@dataclass(frozen=True)
class ContactTouchAC32SStepResult:
    """Auditable output of a single AC.32S timestep-invariant diagnostic step."""

    controller_version: str
    stage: str
    operational_mode: int
    q_target: np.ndarray
    rejected: bool
    abort_reason: Optional[str]
    termination_reason: Optional[str]
    dt_s_used: Optional[float]
    commanded_descent_velocity_m_s: float
    commanded_cartesian_delta_m: Tuple[float, float, float]
    contact_detected: bool
    contact_confirmed: bool
    contact_force_norm_n: Optional[float]
    peak_substep_force_norm_n: Optional[float]
    radial_alignment_error_m: Optional[float]
    target_altitude_m: Optional[float]
    altitude_error_m: Optional[float]
    descent_steps_used: int
    descent_elapsed_s: float
    contact_hold_elapsed_s: float
    clipped: bool
    clip_reasons: Tuple[str, ...]
    min_singular_value: float
    min_joint_limit_margin_rad: float
    diagnostic_accepted: Optional[bool]


class FrankaContactTouchDiagnosticAC32S:
    """Fail-closed timestep-invariant controlled contact-touch controller (AC.32S / AC.33R1).

    All 14 owner-controlled engineering parameters and ``expected_substeps_per_control``
    are REQUIRED keyword-only arguments with NO numerical defaults.
    """

    def __init__(
        self,
        *,
        contact_force_threshold_n: float,
        abort_force_threshold_n: float,
        descent_velocity_m_s: float,
        max_descent_velocity_m_s: float,
        descent_acceleration_limit_m_s2: float,
        descent_step_limit_m: float,
        retract_velocity_m_s: float,
        retract_clearance_m: float,
        max_dt_jump_ratio: float,
        max_descent_duration_s: float,
        max_descent_steps: int,
        contact_hold_duration_s: float,
        max_below_rim_m: float,
        descent_requires_fine_alignment: bool,
        expected_substeps_per_control: int,
        expected_control_dt_s: Optional[float] = None,
        dt_match_tolerance_s: float = 1e-4,
        peg_radius_m: float = 0.010,
        hole_radius_m: float = 0.01045,
        coarse_alignment_threshold_m: float = 0.004,
        fine_alignment_clearance_fraction: float = 0.65,
        approach_hover_clearance_m: float = 0.040,
        fine_hover_clearance_m: float = 0.008,
        kp_xy: float = 6.5,
        kv_xy: float = 0.40,
        kp_z: float = 3.0,
        kv_z: float = 0.35,
        xy_velocity_limit_m_s: float = 0.22,
        z_hold_velocity_limit_m_s: float = 0.10,
        xy_step_limit_m: float = 0.0022,
        z_step_limit_m: float = 0.0010,
        max_lateral_speed_m_s: float = 0.02,
        damping: float = 0.05,
        min_sv_threshold: float = 1e-4,
        q_ref_lag_limit_rad: float = 0.03,
        joint_limit_soft_margin_rad: float = 0.15,
        joint_limit_avoidance_gain: float = 2.0,
        nullspace_posture_gain: float = 0.5,
        max_divergence_m: float = 0.10,
        tip_offset_local_m: Tuple[float, float, float] = DEFAULT_PEG_TIP_OFFSET_LOCAL_M,
    ) -> None:
        # Strict validation of all 14 owner-controlled parameters (AC33R-D1)
        self.contact_force_threshold_n = _require_positive_float("contact_force_threshold_n", contact_force_threshold_n)
        self.abort_force_threshold_n = _require_positive_float("abort_force_threshold_n", abort_force_threshold_n)
        if self.abort_force_threshold_n <= self.contact_force_threshold_n:
            raise ValueError("abort_force_threshold_n must be > contact_force_threshold_n")
        self.descent_velocity_m_s = _require_positive_float("descent_velocity_m_s", descent_velocity_m_s)
        self.max_descent_velocity_m_s = _require_positive_float("max_descent_velocity_m_s", max_descent_velocity_m_s)
        if self.max_descent_velocity_m_s < self.descent_velocity_m_s:
            raise ValueError("max_descent_velocity_m_s must be >= descent_velocity_m_s")
        self.descent_acceleration_limit_m_s2 = _require_positive_float("descent_acceleration_limit_m_s2", descent_acceleration_limit_m_s2)
        self.descent_step_limit_m = _require_positive_float("descent_step_limit_m", descent_step_limit_m)
        self.retract_velocity_m_s = _require_positive_float("retract_velocity_m_s", retract_velocity_m_s)
        self.retract_clearance_m = _require_nonneg_float("retract_clearance_m", retract_clearance_m)
        self.max_dt_jump_ratio = _require_positive_float("max_dt_jump_ratio", max_dt_jump_ratio)
        if self.max_dt_jump_ratio <= 1.0:
            raise ValueError("max_dt_jump_ratio must be > 1.0")
        self.max_descent_duration_s = _require_positive_float("max_descent_duration_s", max_descent_duration_s)
        self.max_descent_steps = _require_positive_int("max_descent_steps", max_descent_steps)
        self.contact_hold_duration_s = _require_positive_float("contact_hold_duration_s", contact_hold_duration_s)
        self.max_below_rim_m = _require_nonneg_float("max_below_rim_m", max_below_rim_m)
        self.descent_requires_fine_alignment = _require_bool("descent_requires_fine_alignment", descent_requires_fine_alignment)
        # Strict validation of full-rate substep requirement (AC33R-D2)
        self.expected_substeps_per_control = _require_positive_int("expected_substeps_per_control", expected_substeps_per_control)

        if expected_control_dt_s is not None:
            self.expected_control_dt_s: Optional[float] = _require_positive_float("expected_control_dt_s", expected_control_dt_s)
        else:
            self.expected_control_dt_s = None
        self.dt_match_tolerance_s = float(dt_match_tolerance_s)
        self.peg_radius_m = float(peg_radius_m)
        self.hole_radius_m = float(hole_radius_m)
        self.available_radial_clearance_m = max(0.0, self.hole_radius_m - self.peg_radius_m)
        self.coarse_alignment_threshold_m = float(coarse_alignment_threshold_m)
        self.fine_alignment_threshold_m = (
            self.available_radial_clearance_m * float(fine_alignment_clearance_fraction)
        )
        self.approach_hover_clearance_m = float(approach_hover_clearance_m)
        self.fine_hover_clearance_m = float(fine_hover_clearance_m)
        self.kp_xy = float(kp_xy)
        self.kv_xy = float(kv_xy)
        self.kp_z = float(kp_z)
        self.kv_z = float(kv_z)
        self.xy_velocity_limit_m_s = float(xy_velocity_limit_m_s)
        self.z_hold_velocity_limit_m_s = float(z_hold_velocity_limit_m_s)
        self.xy_step_limit_m = float(xy_step_limit_m)
        self.z_step_limit_m = float(z_step_limit_m)
        self.max_lateral_speed_m_s = float(max_lateral_speed_m_s)
        self.damping = float(damping)
        self.min_sv_threshold = float(min_sv_threshold)
        self.q_ref_lag_limit_rad = float(q_ref_lag_limit_rad)
        self.joint_limit_soft_margin_rad = float(joint_limit_soft_margin_rad)
        self.joint_limit_avoidance_gain = float(joint_limit_avoidance_gain)
        self.nullspace_posture_gain = float(nullspace_posture_gain)
        self.max_divergence_m = float(max_divergence_m)
        self.tip_offset_local_m = tuple(float(v) for v in tip_offset_local_m)

        self.reset()

    def reset(self) -> None:
        self._stage: str = STAGE_APPROACH
        self._q_ref: Optional[np.ndarray] = None
        self._prev_dq: np.ndarray = np.zeros((7,), dtype=np.float32)
        self._initial_radial_err_m: Optional[float] = None
        self._last_timestamp_ns: Optional[int] = None
        self._last_dt_s: Optional[float] = None
        self._current_descent_vel_m_s: float = 0.0
        self._descent_steps_used: int = 0
        self._descent_elapsed_s: float = 0.0
        self._contact_hold_elapsed_s: float = 0.0
        self._contact_detected: bool = False
        self._contact_confirmed: bool = False
        self._termination_reason: Optional[str] = None
        self._abort_reason: Optional[str] = None

    @property
    def stage(self) -> str:
        return self._stage

    def _compute_xy_delta(self, err_xy: np.ndarray, vel_xy: np.ndarray, dt_s: float) -> np.ndarray:
        v_cmd = self.kp_xy * err_xy - self.kv_xy * vel_xy
        v_norm = float(np.linalg.norm(v_cmd))
        if v_norm > self.xy_velocity_limit_m_s and v_norm > 1e-12:
            v_cmd = v_cmd * (self.xy_velocity_limit_m_s / v_norm)
        dx = v_cmd * dt_s
        d_norm = float(np.linalg.norm(dx))
        if d_norm > self.xy_step_limit_m and d_norm > 1e-12:
            dx = dx * (self.xy_step_limit_m / d_norm)
        return dx.astype(np.float32)

    def _compute_z_hold_delta(self, z_target: float, z_curr: float, vel_z: float, dt_s: float) -> float:
        v_z = self.kp_z * (float(z_target) - float(z_curr)) - self.kv_z * float(vel_z)
        v_z = float(np.clip(v_z, -self.z_hold_velocity_limit_m_s, self.z_hold_velocity_limit_m_s))
        dz = v_z * dt_s
        return float(np.clip(dz, -self.z_step_limit_m, self.z_step_limit_m))

    def _abort(
        self,
        q_curr: np.ndarray,
        reason: str,
        *,
        dt_s_used: Optional[float] = None,
        contact_force_norm_n: Optional[float] = None,
        peak_substep_force_norm_n: Optional[float] = None,
        radial_err: Optional[float] = None,
        target_altitude_m: Optional[float] = None,
        alt_err: Optional[float] = None,
        min_sv: float = 0.0,
    ) -> ContactTouchAC32SStepResult:
        self._stage = STAGE_ABORT
        self._abort_reason = reason
        self._termination_reason = reason
        self._current_descent_vel_m_s = 0.0
        min_margin = float(
            np.min(np.minimum(q_curr - FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD - q_curr))
        )
        return ContactTouchAC32SStepResult(
            controller_version=CONTROLLER_AC32S_VERSION,
            stage=STAGE_ABORT,
            operational_mode=STAGE_TO_MODE[STAGE_ABORT],
            q_target=q_curr.astype(np.float32).copy(),
            rejected=True,
            abort_reason=reason,
            termination_reason=reason,
            dt_s_used=dt_s_used,
            commanded_descent_velocity_m_s=0.0,
            commanded_cartesian_delta_m=(0.0, 0.0, 0.0),
            contact_detected=self._contact_detected,
            contact_confirmed=self._contact_confirmed,
            contact_force_norm_n=contact_force_norm_n,
            peak_substep_force_norm_n=peak_substep_force_norm_n,
            radial_alignment_error_m=round(radial_err, 6) if radial_err is not None else None,
            target_altitude_m=round(target_altitude_m, 6) if target_altitude_m is not None else None,
            altitude_error_m=round(alt_err, 6) if alt_err is not None else None,
            descent_steps_used=self._descent_steps_used,
            descent_elapsed_s=round(self._descent_elapsed_s, 6),
            contact_hold_elapsed_s=round(self._contact_hold_elapsed_s, 6),
            clipped=False,
            clip_reasons=(),
            min_singular_value=float(min_sv),
            min_joint_limit_margin_rad=round(min_margin, 6),
            diagnostic_accepted=False,
        )

    def _compute_joint_limit_repulsion(self, q_arr: np.ndarray) -> Tuple[np.ndarray, bool]:
        rep = np.zeros((7,), dtype=np.float64)
        active = False
        for i in range(7):
            low = float(FRANKA_JOINT_LOWER_RAD[i])
            high = float(FRANKA_JOINT_UPPER_RAD[i])
            margin_low = float(q_arr[i]) - low
            margin_high = high - float(q_arr[i])
            if margin_low < self.joint_limit_soft_margin_rad:
                frac = (self.joint_limit_soft_margin_rad - margin_low) / self.joint_limit_soft_margin_rad
                rep[i] += self.joint_limit_avoidance_gain * max(0.0, frac)
                active = True
            elif margin_high < self.joint_limit_soft_margin_rad:
                frac = (self.joint_limit_soft_margin_rad - margin_high) / self.joint_limit_soft_margin_rad
                rep[i] -= self.joint_limit_avoidance_gain * max(0.0, frac)
                active = True
        return rep, active

    def step(
        self,
        *,
        step_idx: int,
        q_curr: np.ndarray,
        hole_center_xyz: Tuple[float, float, float],
        contact_force_n: Optional[np.ndarray],
        control_dt_s: Optional[float],
        substep_force_norms_n: Optional[Sequence[float]],
        peg_quat_wxyz: Optional[Sequence[float]],
        timestamp_ns: Optional[int] = None,
        jacobian: Optional[np.ndarray] = None,
        peg_tip_pos_m: Optional[np.ndarray] = None,
        peg_tip_velocity_m_s: Optional[np.ndarray] = None,
        contact_sensor_valid: bool = True,
    ) -> ContactTouchAC32SStepResult:
        """Compute one fail-closed, timestep-invariant AC.32S diagnostic step."""
        q_arr = np.asarray(q_curr, dtype=np.float32).reshape(-1)
        if q_arr.shape != (7,) or not bool(np.isfinite(q_arr).all()):
            return self._abort(np.zeros((7,), dtype=np.float32), "invalid_q_curr")

        if self._stage == STAGE_ABORT:
            return self._abort(q_arr, self._abort_reason or "already_aborted")

        # Strict fail-closed control timestep validation
        if control_dt_s is None or isinstance(control_dt_s, bool) or not isinstance(control_dt_s, (int, float)):
            return self._abort(q_arr, f"missing_or_invalid_control_dt_s:{control_dt_s!r}")
        dt_s = float(control_dt_s)
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            return self._abort(q_arr, f"invalid_control_dt_s:{dt_s}")
        if self.expected_control_dt_s is not None and abs(dt_s - self.expected_control_dt_s) > self.dt_match_tolerance_s:
            return self._abort(
                q_arr,
                f"control_dt_mismatch:got={dt_s:.6f}s,expected={self.expected_control_dt_s:.6f}s",
                dt_s_used=dt_s,
            )
        if self._last_dt_s is not None and dt_s > self._last_dt_s * self.max_dt_jump_ratio:
            return self._abort(
                q_arr,
                f"abrupt_timestep_jump:dt={dt_s:.6f}s>prev*{self.max_dt_jump_ratio:.2f}",
                dt_s_used=dt_s,
            )

        # Strict timestamp monotonicity validation
        if timestamp_ns is not None:
            if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int) or timestamp_ns < 0:
                return self._abort(q_arr, f"invalid_timestamp_ns:{timestamp_ns!r}", dt_s_used=dt_s)
            if self._last_timestamp_ns is not None and timestamp_ns <= self._last_timestamp_ns:
                return self._abort(
                    q_arr,
                    f"non_monotonic_timestamp_ns:{timestamp_ns}<={self._last_timestamp_ns}",
                    dt_s_used=dt_s,
                )
            self._last_timestamp_ns = timestamp_ns
        self._last_dt_s = dt_s

        # Internal peg-orientation safety guard (AC33R-D3)
        ori_ok, ori_err = validate_peg_quat_wxyz_downward(peg_quat_wxyz)
        if not ori_ok:
            return self._abort(q_arr, ori_err or "invalid_peg_orientation", dt_s_used=dt_s)

        # Validate peg-tip state
        if peg_tip_pos_m is None or peg_tip_velocity_m_s is None:
            fk_tip, _ = compute_franka_7dof_peg_tip_fk_and_jacobian(
                q_arr, tip_offset_local_m=self.tip_offset_local_m
            )
            tip = fk_tip if peg_tip_pos_m is None else np.asarray(peg_tip_pos_m, dtype=np.float32).reshape(-1)
            vel = (
                np.zeros((3,), dtype=np.float32)
                if peg_tip_velocity_m_s is None
                else np.asarray(peg_tip_velocity_m_s, dtype=np.float32).reshape(-1)
            )
        else:
            tip = np.asarray(peg_tip_pos_m, dtype=np.float32).reshape(-1)
            vel = np.asarray(peg_tip_velocity_m_s, dtype=np.float32).reshape(-1)

        if tip.shape != (3,) or vel.shape != (3,) or not bool(np.isfinite(tip).all()) or not bool(np.isfinite(vel).all()):
            return self._abort(q_arr, "invalid_or_non_finite_peg_tip_state", dt_s_used=dt_s)

        hx, hy, hz = [float(v) for v in hole_center_xyz]
        err_xy = np.array([hx - float(tip[0]), hy - float(tip[1])], dtype=np.float32)
        radial_err = float(math.hypot(float(tip[0]) - hx, float(tip[1]) - hy))
        lat_speed = float(math.hypot(float(vel[0]), float(vel[1])))

        if self._initial_radial_err_m is None:
            self._initial_radial_err_m = radial_err
        elif radial_err > self._initial_radial_err_m + self.max_divergence_m:
            return self._abort(q_arr, f"radial_divergence_exceeded:{radial_err:.4f}m", dt_s_used=dt_s, radial_err=radial_err)

        # Fail closed on missing/invalid contact force telemetry
        if not contact_sensor_valid or contact_force_n is None:
            return self._abort(q_arr, "invalid_force_telemetry", dt_s_used=dt_s, radial_err=radial_err)
        cf = np.asarray(contact_force_n, dtype=np.float32).reshape(-1)
        if cf.shape != (3,) or not bool(np.isfinite(cf).all()):
            return self._abort(q_arr, "invalid_force_telemetry", dt_s_used=dt_s, radial_err=radial_err)
        force_norm = float(np.linalg.norm(cf))

        # Mandatory full-rate physics substep force telemetry validation (AC33R-D2)
        if substep_force_norms_n is None or isinstance(substep_force_norms_n, (str, bytes, dict)):
            return self._abort(
                q_arr,
                "missing_substep_telemetry:substep_force_norms_n_required",
                dt_s_used=dt_s,
                contact_force_norm_n=force_norm,
                radial_err=radial_err,
            )
        try:
            sub_list = list(substep_force_norms_n)
        except TypeError:
            return self._abort(
                q_arr,
                "invalid_substep_telemetry_container",
                dt_s_used=dt_s,
                contact_force_norm_n=force_norm,
                radial_err=radial_err,
            )
        if len(sub_list) != self.expected_substeps_per_control:
            return self._abort(
                q_arr,
                f"missing_substep_telemetry:got={len(sub_list)},expected={self.expected_substeps_per_control}",
                dt_s_used=dt_s,
                contact_force_norm_n=force_norm,
                radial_err=radial_err,
            )
        for s_val in sub_list:
            if isinstance(s_val, bool) or not isinstance(s_val, (int, float)) or not math.isfinite(float(s_val)) or float(s_val) < 0.0:
                return self._abort(
                    q_arr,
                    "invalid_substep_force_value",
                    dt_s_used=dt_s,
                    contact_force_norm_n=force_norm,
                    radial_err=radial_err,
                )
        peak_substep_force = max(float(v) for v in sub_list)

        effective_peak_force = max(force_norm, peak_substep_force)
        if effective_peak_force > self.abort_force_threshold_n:
            return self._abort(
                q_arr,
                f"force_threshold_abort:{effective_peak_force:.3f}N>{self.abort_force_threshold_n:.3f}N",
                dt_s_used=dt_s,
                contact_force_norm_n=force_norm,
                peak_substep_force_norm_n=peak_substep_force,
                radial_err=radial_err,
            )

        z_approach = hz + self.approach_hover_clearance_m
        z_fine_hover = hz + self.fine_hover_clearance_m
        z_retract = hz + self.retract_clearance_m
        z_min_allowed = hz - self.max_below_rim_m
        align_gate_m = (
            self.fine_alignment_threshold_m
            if self.descent_requires_fine_alignment
            else self.coarse_alignment_threshold_m
        )
        in_contact = effective_peak_force >= self.contact_force_threshold_n
        target_v = min(self.descent_velocity_m_s, self.max_descent_velocity_m_s)
        dx_ee = np.zeros((3,), dtype=np.float32)
        cmd_descent_vel = 0.0
        z_target = z_approach

        # Deterministic, timestep-invariant stage machine
        if self._stage == STAGE_APPROACH:
            z_target = z_approach
            if radial_err <= self.coarse_alignment_threshold_m:
                self._stage = STAGE_ALIGNMENT
                z_target = z_fine_hover
            dx_xy = self._compute_xy_delta(err_xy, vel[:2], dt_s)
            dz = self._compute_z_hold_delta(z_target, float(tip[2]), float(vel[2]), dt_s)
            dx_ee = np.array([dx_xy[0], dx_xy[1], dz], dtype=np.float32)

        elif self._stage == STAGE_ALIGNMENT:
            z_target = z_fine_hover
            if radial_err <= align_gate_m and lat_speed <= self.max_lateral_speed_m_s:
                self._stage = STAGE_CONTROLLED_DESCENT
                self._descent_steps_used = 1
                self._descent_elapsed_s = dt_s
                v_next = min(target_v, self._current_descent_vel_m_s + self.descent_acceleration_limit_m_s2 * dt_s)
                self._current_descent_vel_m_s = v_next
                cmd_descent_vel = -v_next
                step_dz = min(v_next * dt_s, self.descent_step_limit_m, max(0.0, float(tip[2]) - z_min_allowed))
                z_target = max(z_min_allowed, float(tip[2]) - step_dz)
                dx_ee = np.array([0.0, 0.0, -step_dz], dtype=np.float32)
            else:
                dx_xy = self._compute_xy_delta(err_xy, vel[:2], dt_s)
                dz = self._compute_z_hold_delta(z_fine_hover, float(tip[2]), float(vel[2]), dt_s)
                dx_ee = np.array([dx_xy[0], dx_xy[1], dz], dtype=np.float32)

        elif self._stage == STAGE_CONTROLLED_DESCENT:
            z_target = z_min_allowed
            if in_contact:
                self._contact_detected = True
                self._current_descent_vel_m_s = 0.0
                self._stage = STAGE_CONTACT_DETECTION
                dx_ee = np.zeros((3,), dtype=np.float32)
            elif float(tip[2]) <= z_min_allowed + 1e-6:
                self._current_descent_vel_m_s = 0.0
                self._termination_reason = "no_contact_envelope_reached"
                self._stage = STAGE_SAFE_RETRACTION
                z_target = z_retract
                step_dz = min(self.retract_velocity_m_s * dt_s, self.z_step_limit_m)
                dx_ee = np.array([0.0, 0.0, step_dz], dtype=np.float32)
            elif self._descent_elapsed_s >= self.max_descent_duration_s - 1e-9:
                self._current_descent_vel_m_s = 0.0
                self._termination_reason = "descent_duration_timeout_no_contact"
                self._stage = STAGE_SAFE_RETRACTION
                z_target = z_retract
                step_dz = min(self.retract_velocity_m_s * dt_s, self.z_step_limit_m)
                dx_ee = np.array([0.0, 0.0, step_dz], dtype=np.float32)
            elif self._descent_steps_used >= self.max_descent_steps:
                self._current_descent_vel_m_s = 0.0
                self._termination_reason = "descent_steps_timeout_no_contact"
                self._stage = STAGE_SAFE_RETRACTION
                z_target = z_retract
                step_dz = min(self.retract_velocity_m_s * dt_s, self.z_step_limit_m)
                dx_ee = np.array([0.0, 0.0, step_dz], dtype=np.float32)
            else:
                self._descent_steps_used += 1
                self._descent_elapsed_s += dt_s
                v_next = min(target_v, self._current_descent_vel_m_s + self.descent_acceleration_limit_m_s2 * dt_s)
                self._current_descent_vel_m_s = v_next
                cmd_descent_vel = -v_next
                step_dz = min(v_next * dt_s, self.descent_step_limit_m, max(0.0, float(tip[2]) - z_min_allowed))
                dx_ee = np.array([0.0, 0.0, -step_dz], dtype=np.float32)

        elif self._stage == STAGE_CONTACT_DETECTION:
            z_target = float(tip[2])
            self._contact_confirmed = True
            self._stage = STAGE_CONTACT_HOLD
            self._contact_hold_elapsed_s = dt_s
            dx_ee = np.zeros((3,), dtype=np.float32)

        elif self._stage == STAGE_CONTACT_HOLD:
            z_target = float(tip[2])
            if self._contact_hold_elapsed_s >= self.contact_hold_duration_s - 1e-9:
                self._termination_reason = "contact_hold_complete"
                self._stage = STAGE_SAFE_RETRACTION
                z_target = z_retract
                step_dz = min(self.retract_velocity_m_s * dt_s, self.z_step_limit_m)
                dx_ee = np.array([0.0, 0.0, step_dz], dtype=np.float32)
            else:
                self._contact_hold_elapsed_s += dt_s
                dx_ee = np.zeros((3,), dtype=np.float32)

        elif self._stage == STAGE_SAFE_RETRACTION:
            z_target = z_retract
            if float(tip[2]) >= z_retract - 1e-4:
                self._stage = STAGE_COMPLETE
                dx_ee = np.zeros((3,), dtype=np.float32)
            else:
                step_dz = min(self.retract_velocity_m_s * dt_s, self.z_step_limit_m, z_retract - float(tip[2]))
                dx_ee = np.array([0.0, 0.0, max(0.0, step_dz)], dtype=np.float32)

        elif self._stage == STAGE_COMPLETE:
            z_target = z_retract
            dx_ee = np.zeros((3,), dtype=np.float32)

        alt_err = z_target - float(tip[2])

        if jacobian is None:
            _, J = compute_franka_7dof_peg_tip_fk_and_jacobian(
                q_arr, tip_offset_local_m=self.tip_offset_local_m
            )
        else:
            J = np.asarray(jacobian, dtype=np.float32)

        dq_raw, min_sv, rej = compute_dls_ik_step(
            J, dx_ee, damping=self.damping, min_sv_threshold=self.min_sv_threshold
        )
        if dq_raw is None or rej is not None:
            return self._abort(
                q_arr,
                rej or "ik_rejected",
                dt_s_used=dt_s,
                contact_force_norm_n=force_norm,
                peak_substep_force_norm_n=peak_substep_force,
                radial_err=radial_err,
                target_altitude_m=z_target,
                alt_err=alt_err,
                min_sv=min_sv,
            )

        rep_vel, rep_active = self._compute_joint_limit_repulsion(q_arr)
        if (rep_active or self.nullspace_posture_gain > 0.0) and self._stage != STAGE_COMPLETE:
            j_pinv = np.linalg.pinv(J.astype(np.float64), rcond=1e-4)
            null_proj = np.eye(7, dtype=np.float64) - j_pinv @ J.astype(np.float64)
            posture_vel = self.nullspace_posture_gain * (
                FRANKA_HOME_Q_RAD.astype(np.float64) - q_arr.astype(np.float64)
            )
            dq_null = null_proj @ ((posture_vel + rep_vel) * dt_s)
            dq_raw = (dq_raw.astype(np.float64) + dq_null).astype(np.float32)

        clip_reasons = []
        dq_cmd = dq_raw / dt_s
        max_ddq = FRANKA_MAX_JOINT_ACC_RAD_S2 * dt_s
        dq_diff = dq_cmd - self._prev_dq
        max_acc_ratio = float(np.max(np.abs(dq_diff) / np.maximum(max_ddq, 1e-12)))
        if max_acc_ratio > 1.0:
            clip_reasons.append("joint_acceleration_limit")
            dq_cmd = self._prev_dq + dq_diff / max_acc_ratio

        max_vel_ratio = float(np.max(np.abs(dq_cmd) / np.maximum(FRANKA_MAX_JOINT_VEL_RAD_S, 1e-12)))
        if max_vel_ratio > 1.0:
            clip_reasons.append("joint_velocity_limit")
            dq_cmd = dq_cmd / max_vel_ratio

        if self._q_ref is None:
            self._q_ref = q_arr.copy()
        else:
            lag = np.clip(self._q_ref - q_arr, -self.q_ref_lag_limit_rad, self.q_ref_lag_limit_rad)
            self._q_ref = q_arr + lag

        q_unclipped = self._q_ref + dq_cmd * dt_s
        q_target = np.clip(q_unclipped, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD).astype(np.float32)
        if not np.allclose(q_target, q_unclipped, atol=1e-7):
            clip_reasons.append("joint_position_limit")
        self._prev_dq = ((q_target - self._q_ref) / dt_s).astype(np.float32)
        self._q_ref = q_target.copy()

        min_margin = float(
            np.min(np.minimum(q_target - FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD - q_target))
        )
        diag_accepted: Optional[bool] = None
        if self._stage == STAGE_COMPLETE:
            diag_accepted = bool(self._contact_detected and self._contact_confirmed)

        return ContactTouchAC32SStepResult(
            controller_version=CONTROLLER_AC32S_VERSION,
            stage=self._stage,
            operational_mode=STAGE_TO_MODE[self._stage],
            q_target=q_target,
            rejected=False,
            abort_reason=None,
            termination_reason=self._termination_reason,
            dt_s_used=dt_s,
            commanded_descent_velocity_m_s=round(cmd_descent_vel, 6),
            commanded_cartesian_delta_m=(
                round(float(dx_ee[0]), 6),
                round(float(dx_ee[1]), 6),
                round(float(dx_ee[2]), 6),
            ),
            contact_detected=self._contact_detected,
            contact_confirmed=self._contact_confirmed,
            contact_force_norm_n=round(force_norm, 6),
            peak_substep_force_norm_n=round(peak_substep_force, 6),
            radial_alignment_error_m=round(radial_err, 6),
            target_altitude_m=round(z_target, 6),
            altitude_error_m=round(alt_err, 6),
            descent_steps_used=self._descent_steps_used,
            descent_elapsed_s=round(self._descent_elapsed_s, 6),
            contact_hold_elapsed_s=round(self._contact_hold_elapsed_s, 6),
            clipped=len(clip_reasons) > 0,
            clip_reasons=tuple(clip_reasons),
            min_singular_value=float(min_sv),
            min_joint_limit_margin_rad=round(min_margin, 6),
            diagnostic_accepted=diag_accepted,
        )
