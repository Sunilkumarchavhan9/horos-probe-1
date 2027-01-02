"""Phase 2.3AC.32 — Isolated Controlled Contact-Touch Diagnostic Controller.

Designed strictly as a **diagnostic-only** controller to replace V2.1's hover-only
trajectory when characterizing ``ContactSensor.data.force_matrix_w`` under real
physical contact near the ``HoleFixture`` rim (``z = 0.035 m``).

Does NOT modify ``franka_peginhole_controller.py`` (V1),
``franka_peginhole_controller_v2.py`` (V2), or
``franka_peginhole_controller_v2_1.py`` (V2.1).

Deterministic stage machine:
    APPROACH -> ALIGNMENT -> CONTROLLED_DESCENT -> CONTACT_DETECTION
             -> CONTACT_HOLD -> SAFE_RETRACTION -> COMPLETE
             (or fail-closed ABORT on safety/telemetry violation)

All numerical parameters derived directly from verified V2.1 / scene geometry
constants. Parameters lacking explicit owner approval for live contact runs are
documented in ``AC32_PARAMETER_APPROVAL_STATUS`` as
``REQUIRES_ENGINEERING_APPROVAL``.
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

CONTROLLER_AC32_VERSION = "probe1_contact_touch_diagnostic_ac32_v1.0"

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

# Explicit audit table distinguishing geometry/V2.1-derived constants from
# parameters requiring owner engineering approval before live execution.
AC32_PARAMETER_APPROVAL_STATUS: Dict[str, str] = {
    "peg_radius_m": "GEOMETRY_VERIFIED_FROM_V2_1",
    "hole_radius_m": "GEOMETRY_VERIFIED_FROM_V2_1",
    "approach_hover_clearance_m": "INHERITED_FROM_V2_1",
    "fine_hover_clearance_m": "INHERITED_FROM_V2_1",
    "coarse_alignment_threshold_m": "INHERITED_FROM_V2_1",
    "max_lateral_speed_m_s": "INHERITED_FROM_V2_1",
    "xy_step_limit_m": "INHERITED_FROM_V2_1",
    "z_step_limit_m": "INHERITED_FROM_V2_1",
    "q_ref_lag_limit_rad": "INHERITED_FROM_V2_1",
    "joint_limit_soft_margin_rad": "INHERITED_FROM_V2_1",
    "contact_force_threshold_n": "REQUIRES_ENGINEERING_APPROVAL",
    "abort_force_threshold_n": "REQUIRES_ENGINEERING_APPROVAL",
    "descent_step_m": "REQUIRES_ENGINEERING_APPROVAL",
    "max_below_rim_m": "REQUIRES_ENGINEERING_APPROVAL",
    "max_descent_steps": "REQUIRES_ENGINEERING_APPROVAL",
    "contact_hold_steps": "REQUIRES_ENGINEERING_APPROVAL",
    "retract_clearance_m": "REQUIRES_ENGINEERING_APPROVAL",
    "descent_requires_fine_alignment": "REQUIRES_ENGINEERING_APPROVAL",
    "expected_substeps_per_control": "CONFIG_VERIFIED_500HZ_OVER_100HZ",
}


@dataclass(frozen=True)
class ContactTouchAC32StepResult:
    """Auditable output of a single AC.32 diagnostic control step."""

    controller_version: str
    stage: str
    operational_mode: int
    q_target: np.ndarray
    rejected: bool
    abort_reason: Optional[str]
    termination_reason: Optional[str]
    contact_detected: bool
    contact_confirmed: bool
    contact_force_norm_n: Optional[float]
    peak_substep_force_norm_n: Optional[float]
    radial_alignment_error_m: Optional[float]
    target_altitude_m: Optional[float]
    altitude_error_m: Optional[float]
    commanded_cartesian_delta_m: Tuple[float, float, float]
    descent_steps_used: int
    contact_hold_steps_used: int
    clipped: bool
    clip_reasons: Tuple[str, ...]
    min_singular_value: float
    min_joint_limit_margin_rad: float
    diagnostic_accepted: Optional[bool]


class FrankaContactTouchDiagnosticAC32:
    """Deterministic, fail-closed controlled contact-touch diagnostic controller."""

    def __init__(
        self,
        *,
        contact_force_threshold_n: float = 0.5,
        abort_force_threshold_n: float = 25.0,
        peg_radius_m: float = 0.010,
        hole_radius_m: float = 0.01045,
        coarse_alignment_threshold_m: float = 0.004,
        fine_alignment_clearance_fraction: float = 0.65,
        descent_requires_fine_alignment: bool = False,
        approach_hover_clearance_m: float = 0.040,
        fine_hover_clearance_m: float = 0.008,
        retract_clearance_m: float = 0.008,
        max_below_rim_m: float = 0.0,
        kp_xy: float = 6.5,
        kv_xy: float = 0.40,
        kp_z: float = 3.0,
        kv_z: float = 0.35,
        xy_step_limit_m: float = 0.0022,
        z_step_limit_m: float = 0.0010,
        descent_step_m: float = 0.0010,
        retract_step_m: float = 0.0010,
        max_lateral_speed_m_s: float = 0.02,
        max_descent_steps: int = 40,
        contact_hold_steps: int = 5,
        expected_substeps_per_control: int = 5,
        damping: float = 0.05,
        min_sv_threshold: float = 1e-4,
        q_ref_lag_limit_rad: float = 0.03,
        joint_limit_soft_margin_rad: float = 0.15,
        joint_limit_avoidance_gain: float = 2.0,
        nullspace_posture_gain: float = 0.5,
        max_divergence_m: float = 0.10,
        tip_offset_local_m: Tuple[float, float, float] = DEFAULT_PEG_TIP_OFFSET_LOCAL_M,
    ) -> None:
        if contact_force_threshold_n <= 0.0 or not math.isfinite(contact_force_threshold_n):
            raise ValueError("contact_force_threshold_n must be positive and finite")
        if abort_force_threshold_n <= contact_force_threshold_n or not math.isfinite(abort_force_threshold_n):
            raise ValueError("abort_force_threshold_n must be finite and greater than contact_force_threshold_n")
        if descent_step_m <= 0.0 or descent_step_m > z_step_limit_m:
            raise ValueError("descent_step_m must satisfy 0 < descent_step_m <= z_step_limit_m")
        if retract_step_m <= 0.0 or retract_step_m > z_step_limit_m:
            raise ValueError("retract_step_m must satisfy 0 < retract_step_m <= z_step_limit_m")
        if max_below_rim_m < 0.0 or not math.isfinite(max_below_rim_m):
            raise ValueError("max_below_rim_m must be finite and non-negative")
        if max_descent_steps < 1 or contact_hold_steps < 1 or expected_substeps_per_control < 1:
            raise ValueError("step counts must be >= 1")

        self.contact_force_threshold_n = float(contact_force_threshold_n)
        self.abort_force_threshold_n = float(abort_force_threshold_n)
        self.peg_radius_m = float(peg_radius_m)
        self.hole_radius_m = float(hole_radius_m)
        self.available_radial_clearance_m = max(0.0, self.hole_radius_m - self.peg_radius_m)
        self.coarse_alignment_threshold_m = float(coarse_alignment_threshold_m)
        self.fine_alignment_threshold_m = (
            self.available_radial_clearance_m * float(fine_alignment_clearance_fraction)
        )
        self.descent_requires_fine_alignment = bool(descent_requires_fine_alignment)
        self.approach_hover_clearance_m = float(approach_hover_clearance_m)
        self.fine_hover_clearance_m = float(fine_hover_clearance_m)
        self.retract_clearance_m = float(retract_clearance_m)
        self.max_below_rim_m = float(max_below_rim_m)
        self.kp_xy = float(kp_xy)
        self.kv_xy = float(kv_xy)
        self.kp_z = float(kp_z)
        self.kv_z = float(kv_z)
        self.xy_step_limit_m = float(xy_step_limit_m)
        self.z_step_limit_m = float(z_step_limit_m)
        self.descent_step_m = float(descent_step_m)
        self.retract_step_m = float(retract_step_m)
        self.max_lateral_speed_m_s = float(max_lateral_speed_m_s)
        self.max_descent_steps = int(max_descent_steps)
        self.contact_hold_steps = int(contact_hold_steps)
        self.expected_substeps_per_control = int(expected_substeps_per_control)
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
        self._descent_steps_used: int = 0
        self._contact_hold_steps_used: int = 0
        self._contact_detected: bool = False
        self._contact_confirmed: bool = False
        self._termination_reason: Optional[str] = None
        self._abort_reason: Optional[str] = None

    @property
    def stage(self) -> str:
        return self._stage

    @property
    def contact_detected(self) -> bool:
        return self._contact_detected

    def _compute_xy_delta(self, err_xy: np.ndarray, vel_xy: np.ndarray, dt_s: float) -> np.ndarray:
        v_cmd = self.kp_xy * err_xy - self.kv_xy * vel_xy
        dx = v_cmd * float(dt_s)
        norm = float(np.linalg.norm(dx))
        if norm > self.xy_step_limit_m and norm > 1e-12:
            dx = dx * (self.xy_step_limit_m / norm)
        return dx.astype(np.float32)

    def _compute_z_hold_delta(self, z_target: float, z_curr: float, vel_z: float, dt_s: float) -> float:
        v_z = self.kp_z * (float(z_target) - float(z_curr)) - self.kv_z * float(vel_z)
        dz = float(v_z) * float(dt_s)
        return float(np.clip(dz, -self.z_step_limit_m, self.z_step_limit_m))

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

    def _abort(
        self,
        q_curr: np.ndarray,
        reason: str,
        *,
        contact_force_norm_n: Optional[float] = None,
        peak_substep_force_norm_n: Optional[float] = None,
        radial_err: Optional[float] = None,
        target_altitude_m: Optional[float] = None,
        alt_err: Optional[float] = None,
        min_sv: float = 0.0,
    ) -> ContactTouchAC32StepResult:
        self._stage = STAGE_ABORT
        self._abort_reason = reason
        self._termination_reason = reason
        min_margin = float(
            np.min(np.minimum(q_curr - FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD - q_curr))
        )
        return ContactTouchAC32StepResult(
            controller_version=CONTROLLER_AC32_VERSION,
            stage=STAGE_ABORT,
            operational_mode=STAGE_TO_MODE[STAGE_ABORT],
            q_target=q_curr.astype(np.float32).copy(),
            rejected=True,
            abort_reason=reason,
            termination_reason=reason,
            contact_detected=self._contact_detected,
            contact_confirmed=self._contact_confirmed,
            contact_force_norm_n=contact_force_norm_n,
            peak_substep_force_norm_n=peak_substep_force_norm_n,
            radial_alignment_error_m=round(radial_err, 6) if radial_err is not None else None,
            target_altitude_m=round(target_altitude_m, 6) if target_altitude_m is not None else None,
            altitude_error_m=round(alt_err, 6) if alt_err is not None else None,
            commanded_cartesian_delta_m=(0.0, 0.0, 0.0),
            descent_steps_used=self._descent_steps_used,
            contact_hold_steps_used=self._contact_hold_steps_used,
            clipped=False,
            clip_reasons=(),
            min_singular_value=float(min_sv),
            min_joint_limit_margin_rad=round(min_margin, 6),
            diagnostic_accepted=False,
        )

    def step(
        self,
        *,
        step_idx: int,
        q_curr: np.ndarray,
        hole_center_xyz: Tuple[float, float, float],
        contact_force_n: Optional[np.ndarray],
        dt_s: float = 0.01,
        timestamp_ns: Optional[int] = None,
        jacobian: Optional[np.ndarray] = None,
        peg_tip_pos_m: Optional[np.ndarray] = None,
        peg_tip_velocity_m_s: Optional[np.ndarray] = None,
        contact_sensor_valid: bool = True,
        substep_force_norms_n: Optional[Sequence[float]] = None,
    ) -> ContactTouchAC32StepResult:
        """Compute one deterministic AC.32 diagnostic step."""
        q_arr = np.asarray(q_curr, dtype=np.float32).reshape(-1)
        if q_arr.shape != (7,) or not bool(np.isfinite(q_arr).all()):
            return self._abort(np.zeros((7,), dtype=np.float32), "invalid_q_curr")

        if self._stage == STAGE_ABORT:
            return self._abort(q_arr, self._abort_reason or "already_aborted")

        # Validate timestamp monotonicity and dt_s
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            return self._abort(q_arr, f"invalid_dt_s:{dt_s}")
        if timestamp_ns is not None:
            if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int) or timestamp_ns < 0:
                return self._abort(q_arr, f"invalid_timestamp_ns:{timestamp_ns!r}")
            if self._last_timestamp_ns is not None and timestamp_ns <= self._last_timestamp_ns:
                return self._abort(
                    q_arr,
                    f"non_monotonic_timestamp_ns:{timestamp_ns}<={self._last_timestamp_ns}",
                )
            self._last_timestamp_ns = timestamp_ns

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
            return self._abort(q_arr, "invalid_or_non_finite_peg_tip_state")

        hx, hy, hz = [float(v) for v in hole_center_xyz]
        err_xy = np.array([hx - float(tip[0]), hy - float(tip[1])], dtype=np.float32)
        radial_err = float(math.hypot(float(tip[0]) - hx, float(tip[1]) - hy))
        lat_speed = float(math.hypot(float(vel[0]), float(vel[1])))

        if self._initial_radial_err_m is None:
            self._initial_radial_err_m = radial_err
        elif radial_err > self._initial_radial_err_m + self.max_divergence_m:
            return self._abort(
                q_arr,
                f"radial_divergence_exceeded:{radial_err:.4f}m",
                radial_err=radial_err,
            )

        # Fail closed on missing/invalid contact force telemetry
        if not contact_sensor_valid or contact_force_n is None:
            return self._abort(q_arr, "invalid_force_telemetry", radial_err=radial_err)
        cf = np.asarray(contact_force_n, dtype=np.float32).reshape(-1)
        if cf.shape != (3,) or not bool(np.isfinite(cf).all()):
            return self._abort(q_arr, "invalid_force_telemetry", radial_err=radial_err)
        force_norm = float(np.linalg.norm(cf))

        # Validate optional 500 Hz substep force telemetry
        peak_substep_force: Optional[float] = None
        if substep_force_norms_n is not None:
            sub_list = list(substep_force_norms_n)
            if len(sub_list) != self.expected_substeps_per_control:
                return self._abort(
                    q_arr,
                    f"missing_substep_telemetry:got={len(sub_list)},expected={self.expected_substeps_per_control}",
                    contact_force_norm_n=force_norm,
                    radial_err=radial_err,
                )
            for s_val in sub_list:
                if isinstance(s_val, bool) or not isinstance(s_val, (int, float)) or not math.isfinite(float(s_val)) or float(s_val) < 0.0:
                    return self._abort(
                        q_arr,
                        "invalid_substep_force_value",
                        contact_force_norm_n=force_norm,
                        radial_err=radial_err,
                    )
            peak_substep_force = max(float(v) for v in sub_list)

        effective_peak_force = max(force_norm, peak_substep_force) if peak_substep_force is not None else force_norm
        if effective_peak_force > self.abort_force_threshold_n:
            return self._abort(
                q_arr,
                f"force_threshold_abort:{effective_peak_force:.3f}N>{self.abort_force_threshold_n:.3f}N",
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
        dx_ee = np.zeros((3,), dtype=np.float32)
        z_target = z_approach

        # Deterministic stage transitions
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
                z_target = max(z_min_allowed, float(tip[2]) - self.descent_step_m)
                dx_ee = np.array([0.0, 0.0, -self.descent_step_m], dtype=np.float32)
            else:
                dx_xy = self._compute_xy_delta(err_xy, vel[:2], dt_s)
                dz = self._compute_z_hold_delta(z_fine_hover, float(tip[2]), float(vel[2]), dt_s)
                dx_ee = np.array([dx_xy[0], dx_xy[1], dz], dtype=np.float32)

        elif self._stage == STAGE_CONTROLLED_DESCENT:
            z_target = z_min_allowed
            if in_contact:
                self._contact_detected = True
                self._stage = STAGE_CONTACT_DETECTION
                dx_ee = np.zeros((3,), dtype=np.float32)
            elif float(tip[2]) <= z_min_allowed + 1e-6:
                self._termination_reason = "no_contact_envelope_reached"
                self._stage = STAGE_SAFE_RETRACTION
                z_target = z_retract
                dx_ee = np.array([0.0, 0.0, self.retract_step_m], dtype=np.float32)
            elif self._descent_steps_used >= self.max_descent_steps:
                self._termination_reason = "contact_timeout_no_contact"
                self._stage = STAGE_SAFE_RETRACTION
                z_target = z_retract
                dx_ee = np.array([0.0, 0.0, self.retract_step_m], dtype=np.float32)
            else:
                self._descent_steps_used += 1
                step_dz = min(self.descent_step_m, float(tip[2]) - z_min_allowed)
                dx_ee = np.array([0.0, 0.0, -step_dz], dtype=np.float32)

        elif self._stage == STAGE_CONTACT_DETECTION:
            z_target = float(tip[2])
            self._contact_confirmed = True
            self._stage = STAGE_CONTACT_HOLD
            self._contact_hold_steps_used = 1
            dx_ee = np.zeros((3,), dtype=np.float32)

        elif self._stage == STAGE_CONTACT_HOLD:
            z_target = float(tip[2])
            if self._contact_hold_steps_used >= self.contact_hold_steps:
                self._termination_reason = "contact_hold_complete"
                self._stage = STAGE_SAFE_RETRACTION
                z_target = z_retract
                dx_ee = np.array([0.0, 0.0, self.retract_step_m], dtype=np.float32)
            else:
                self._contact_hold_steps_used += 1
                dx_ee = np.zeros((3,), dtype=np.float32)

        elif self._stage == STAGE_SAFE_RETRACTION:
            z_target = z_retract
            if float(tip[2]) >= z_retract - 1e-4:
                self._stage = STAGE_COMPLETE
                dx_ee = np.zeros((3,), dtype=np.float32)
            else:
                step_dz = min(self.retract_step_m, z_retract - float(tip[2]))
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
            dq_null = null_proj @ ((posture_vel + rep_vel) * float(dt_s))
            dq_raw = (dq_raw.astype(np.float64) + dq_null).astype(np.float32)

        clip_reasons = []
        dq_cmd = dq_raw / float(dt_s)
        max_ddq = FRANKA_MAX_JOINT_ACC_RAD_S2 * float(dt_s)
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

        q_unclipped = self._q_ref + dq_cmd * float(dt_s)
        q_target = np.clip(q_unclipped, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD).astype(np.float32)
        if not np.allclose(q_target, q_unclipped, atol=1e-7):
            clip_reasons.append("joint_position_limit")
        self._prev_dq = ((q_target - self._q_ref) / float(dt_s)).astype(np.float32)
        self._q_ref = q_target.copy()

        min_margin = float(
            np.min(np.minimum(q_target - FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD - q_target))
        )
        diag_accepted: Optional[bool] = None
        if self._stage == STAGE_COMPLETE:
            diag_accepted = bool(self._contact_detected and self._contact_confirmed)

        return ContactTouchAC32StepResult(
            controller_version=CONTROLLER_AC32_VERSION,
            stage=self._stage,
            operational_mode=STAGE_TO_MODE[self._stage],
            q_target=q_target,
            rejected=False,
            abort_reason=None,
            termination_reason=self._termination_reason,
            contact_detected=self._contact_detected,
            contact_confirmed=self._contact_confirmed,
            contact_force_norm_n=round(force_norm, 6),
            peak_substep_force_norm_n=round(peak_substep_force, 6) if peak_substep_force is not None else None,
            radial_alignment_error_m=round(radial_err, 6),
            target_altitude_m=round(z_target, 6),
            altitude_error_m=round(alt_err, 6),
            commanded_cartesian_delta_m=(
                round(float(dx_ee[0]), 6),
                round(float(dx_ee[1]), 6),
                round(float(dx_ee[2]), 6),
            ),
            descent_steps_used=self._descent_steps_used,
            contact_hold_steps_used=self._contact_hold_steps_used,
            clipped=len(clip_reasons) > 0,
            clip_reasons=tuple(clip_reasons),
            min_singular_value=float(min_sv),
            min_joint_limit_margin_rad=round(min_margin, 6),
            diagnostic_accepted=diag_accepted,
        )
