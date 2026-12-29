"""Phase 2.3AC.5 — Isolated Controller v2.1 (q_ref lead + J4 soft-margin + XY-priority hover).

Built directly from the live Phase 2.3AC.4 abort snapshot (``fc-01MB19ZB7X1ZCQ4VQCD11RMHKV``):
  - ``panda_joint4`` hit ``LOWER`` limit ``-3.0718007 rad`` (``-7.15e-7 rad`` margin)
    at step 171 while ``peg_tip`` drifted backward from ``x=0.339 m`` to ``x=0.120 m``
    and dropped to ``z=0.038 m`` in ``ALTITUDE_SAFETY_LIFT``.
  - Root cause: ``v2.0`` removed ``v1``'s lag-bounded ``self._q_ref`` integration
    (losing PD lead against gravity/inertia) while commanding aggressive downward
    ``dz`` (``kp_z=8.0, z_step_limit=0.0025 m``) and zero joint-limit repulsion.

Improvements in ``probe1_controller_v2.1`` (preserving ``v1`` and ``v2.0`` untouched):
  1. Restores lag-bounded ``self._q_ref`` integration (``q_ref_lag_limit_rad=0.03``).
  2. XY-priority bounded altitude hold (``kp_z=3.0, z_step_limit_m=0.0010 m``).
  3. Nullspace joint-limit soft-margin repulsion (``soft_margin_rad=0.15``) with
     explicit protection keeping ``panda_joint4`` away from ``-3.0718 rad``.
  4. Persistent away-from-target guard (fails closed if radial error grows steadily).
  5. Retains ``ALTITUDE_SAFETY_LIFT``, strict fine-alignment + lateral settling gate,
     bounded recovery cycles, and all official Franka limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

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

CONTROLLER_V2_1_VERSION = "probe1_controller_v2.1"


@dataclass(frozen=True)
class ControllerV21StepResult:
    """Auditable output of a single Phase 2.3AC.5 controller v2.1 step."""

    controller_version: str
    q_target: np.ndarray
    task_stage: str
    operational_mode: int
    controller_state: str
    rejected: bool
    rejection_reason: Optional[str]
    clipped: bool
    clip_reasons: Tuple[str, ...]
    min_singular_value: float
    radial_alignment_error_m: Optional[float]
    target_altitude_m: Optional[float]
    altitude_error_m: Optional[float]
    commanded_cartesian_delta_m: Tuple[float, float, float]
    altitude_hold_active: bool
    insertion_allowed: bool
    recovery_cycles_used: int
    q_ref_lag_max_rad: float
    joint_limit_repulsion_active: bool
    min_joint_limit_margin_rad: float
    fine_alignment_threshold_m: float
    coarse_alignment_threshold_m: float


class FrankaPegInHoleControllerV21:
    """Controller v2.1: lag-bounded q_ref, XY-priority altitude hold, J4 soft-margin nullspace."""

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
        excessive_force_threshold_n: float = 25.0,
        damping: float = 0.05,
        min_sv_threshold: float = 1e-4,
        peg_radius_m: float = 0.010,
        hole_radius_m: float = 0.01045,
        coarse_alignment_threshold_m: float = 0.004,
        fine_alignment_clearance_fraction: float = 0.65,
        approach_hover_clearance_m: float = 0.040,
        fine_hover_clearance_m: float = 0.008,
        min_safe_approach_clearance_m: float = 0.004,
        altitude_error_abort_m: float = 0.050,
        kp_xy: float = 6.5,
        kv_xy: float = 0.40,
        kp_z: float = 3.0,
        kv_z: float = 0.35,
        xy_step_limit_m: float = 0.0022,
        z_step_limit_m: float = 0.0010,
        insertion_step_m: float = 0.0015,
        max_lateral_speed_for_insertion_m_s: float = 0.02,
        max_recovery_cycles: int = 5,
        recovery_steps_per_cycle: int = 4,
        q_ref_lag_limit_rad: float = 0.03,
        joint_limit_soft_margin_rad: float = 0.15,
        joint_limit_avoidance_gain: float = 2.0,
        nullspace_posture_gain: float = 0.5,
        max_divergence_m: float = 0.10,
        tip_offset_local_m: Tuple[float, float, float] = DEFAULT_PEG_TIP_OFFSET_LOCAL_M,
    ) -> None:
        self.contact_force_threshold_n = float(contact_force_threshold_n)
        self.excessive_force_threshold_n = float(excessive_force_threshold_n)
        self.damping = float(damping)
        self.min_sv_threshold = float(min_sv_threshold)
        self.peg_radius_m = float(peg_radius_m)
        self.hole_radius_m = float(hole_radius_m)
        self.available_radial_clearance_m = max(0.0, self.hole_radius_m - self.peg_radius_m)
        self.coarse_alignment_threshold_m = float(coarse_alignment_threshold_m)
        self.fine_alignment_threshold_m = (
            self.available_radial_clearance_m * float(fine_alignment_clearance_fraction)
        )
        self.approach_hover_clearance_m = float(approach_hover_clearance_m)
        self.fine_hover_clearance_m = float(fine_hover_clearance_m)
        self.min_safe_approach_clearance_m = float(min_safe_approach_clearance_m)
        self.altitude_error_abort_m = float(altitude_error_abort_m)
        self.kp_xy = float(kp_xy)
        self.kv_xy = float(kv_xy)
        self.kp_z = float(kp_z)
        self.kv_z = float(kv_z)
        self.xy_step_limit_m = float(xy_step_limit_m)
        self.z_step_limit_m = float(z_step_limit_m)
        self.insertion_step_m = float(insertion_step_m)
        self.max_lateral_speed_for_insertion_m_s = float(max_lateral_speed_for_insertion_m_s)
        self.max_recovery_cycles = int(max_recovery_cycles)
        self.recovery_steps_per_cycle = int(recovery_steps_per_cycle)
        self.q_ref_lag_limit_rad = float(q_ref_lag_limit_rad)
        self.joint_limit_soft_margin_rad = float(joint_limit_soft_margin_rad)
        self.joint_limit_avoidance_gain = float(joint_limit_avoidance_gain)
        self.nullspace_posture_gain = float(nullspace_posture_gain)
        self.max_divergence_m = float(max_divergence_m)
        self.tip_offset_local_m = tuple(float(x) for x in tip_offset_local_m)

        self._prev_dq = np.zeros((7,), dtype=np.float32)
        self._q_ref: Optional[np.ndarray] = None
        self._recovery_steps_remaining = 0
        self._recovery_cycles_used = 0
        self._initial_radial_err_m: Optional[float] = None

    def reset(self, seed: int = 0) -> None:
        _ = int(seed)
        self._prev_dq = np.zeros((7,), dtype=np.float32)
        self._q_ref = None
        self._recovery_steps_remaining = 0
        self._recovery_cycles_used = 0
        self._initial_radial_err_m = None

    def _reject(self, q_curr: np.ndarray, reason: str, *, min_sv: float = 0.0) -> ControllerV21StepResult:
        q_safe = np.clip(
            np.nan_to_num(q_curr, nan=0.0),
            FRANKA_JOINT_LOWER_RAD,
            FRANKA_JOINT_UPPER_RAD,
        ).astype(np.float32)
        min_margin = float(
            np.min(np.minimum(q_safe - FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD - q_safe))
        )
        return ControllerV21StepResult(
            controller_version=CONTROLLER_V2_1_VERSION,
            q_target=q_safe,
            task_stage="terminal",
            operational_mode=4,
            controller_state="FAIL_CLOSED",
            rejected=True,
            rejection_reason=reason,
            clipped=False,
            clip_reasons=(),
            min_singular_value=min_sv,
            radial_alignment_error_m=None,
            target_altitude_m=None,
            altitude_error_m=None,
            commanded_cartesian_delta_m=(0.0, 0.0, 0.0),
            altitude_hold_active=False,
            insertion_allowed=False,
            recovery_cycles_used=self._recovery_cycles_used,
            q_ref_lag_max_rad=0.0,
            joint_limit_repulsion_active=False,
            min_joint_limit_margin_rad=round(min_margin, 6),
            fine_alignment_threshold_m=self.fine_alignment_threshold_m,
            coarse_alignment_threshold_m=self.coarse_alignment_threshold_m,
        )

    def _compute_xy_delta(self, err_xy: np.ndarray, vel_xy: np.ndarray, dt_s: float) -> np.ndarray:
        v_cmd = self.kp_xy * err_xy - self.kv_xy * vel_xy
        dx = v_cmd * float(dt_s)
        norm = float(np.linalg.norm(dx))
        if norm > self.xy_step_limit_m > 0.0:
            dx = dx * (self.xy_step_limit_m / norm)
        return dx.astype(np.float32)

    def _compute_z_hold_delta(self, z_target: float, z_curr: float, vz_curr: float, dt_s: float) -> float:
        vz_cmd = self.kp_z * (float(z_target) - float(z_curr)) - self.kv_z * float(vz_curr)
        dz = vz_cmd * float(dt_s)
        return float(max(-self.z_step_limit_m, min(self.z_step_limit_m, dz)))

    def _compute_joint_limit_repulsion(self, q_arr: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Smooth repulsive velocity pushing any joint out of its soft limit margin."""
        rep = np.zeros((7,), dtype=np.float64)
        active = False
        m = self.joint_limit_soft_margin_rad
        if m <= 0.0 or self.joint_limit_avoidance_gain <= 0.0:
            return rep, False
        for j in range(7):
            lo = float(FRANKA_JOINT_LOWER_RAD[j])
            hi = float(FRANKA_JOINT_UPPER_RAD[j])
            qj = float(q_arr[j])
            if qj < lo + m:
                rep[j] += self.joint_limit_avoidance_gain * ((lo + m - qj) / m)
                active = True
            elif qj > hi - m:
                rep[j] -= self.joint_limit_avoidance_gain * ((qj - (hi - m)) / m)
                active = True
        return rep, active

    def compute_safe_action(
        self,
        *,
        step_idx: int,
        num_steps: int,
        q_curr: np.ndarray,
        hole_center_xyz: Tuple[float, float, float],
        contact_force_n: Optional[np.ndarray],
        action_scale: float = 0.015,
        dt_s: float = 0.01,
        jacobian: Optional[np.ndarray] = None,
        peg_tip_pos_m: Optional[np.ndarray] = None,
        peg_tip_velocity_m_s: Optional[np.ndarray] = None,
        contact_sensor_valid: bool = True,
    ) -> ControllerV21StepResult:
        _ = action_scale
        q_arr = np.asarray(q_curr, dtype=np.float32).reshape(-1)
        if q_arr.shape != (7,) or not bool(np.isfinite(q_arr).all()):
            return self._reject(np.zeros(7, dtype=np.float32), "invalid_q_curr")
        if peg_tip_pos_m is None or peg_tip_velocity_m_s is None:
            return self._reject(q_arr, "missing_peg_tip_state")
        tip = np.asarray(peg_tip_pos_m, dtype=np.float32).reshape(-1)
        vel = np.asarray(peg_tip_velocity_m_s, dtype=np.float32).reshape(-1)
        if tip.shape != (3,) or vel.shape != (3,) or not bool(np.isfinite(tip).all()) or not bool(np.isfinite(vel).all()):
            return self._reject(q_arr, "invalid_or_non_finite_peg_tip_state")
        if not math.isfinite(dt_s) or dt_s <= 0.0 or self.available_radial_clearance_m <= 0.0:
            return self._reject(q_arr, "invalid_dt_or_clearance")

        hx, hy, hz = [float(v) for v in hole_center_xyz]
        err_xy = np.array([hx - float(tip[0]), hy - float(tip[1])], dtype=np.float32)
        radial_err = float(math.hypot(float(tip[0]) - hx, float(tip[1]) - hy))
        lat_speed = float(math.hypot(float(vel[0]), float(vel[1])))

        if self._initial_radial_err_m is None:
            self._initial_radial_err_m = radial_err
        elif radial_err > self._initial_radial_err_m + self.max_divergence_m:
            return self._reject(
                q_arr,
                f"radial_divergence_exceeded: radial={radial_err:.4f}m > init+{self.max_divergence_m:.4f}m",
            )

        sensor_valid = False
        force_norm = 0.0
        if contact_sensor_valid and contact_force_n is not None:
            cf = np.asarray(contact_force_n, dtype=np.float32).reshape(-1)
            if cf.shape == (3,) and bool(np.isfinite(cf).all()):
                sensor_valid = True
                force_norm = float(np.linalg.norm(cf))
        in_contact = sensor_valid and force_norm >= self.contact_force_threshold_n
        excessive_force = sensor_valid and force_norm > self.excessive_force_threshold_n

        coarse_aligned = radial_err <= self.coarse_alignment_threshold_m
        fine_aligned = radial_err <= self.fine_alignment_threshold_m
        lat_settled = lat_speed <= self.max_lateral_speed_for_insertion_m_s

        z_approach = hz + self.approach_hover_clearance_m
        z_fine_hover = hz + self.fine_hover_clearance_m
        z_target = z_approach if not coarse_aligned else z_fine_hover
        alt_err = z_target - float(tip[2])
        altitude_hold_active = False
        insertion_allowed = False
        dx_ee = np.zeros((3,), dtype=np.float32)

        if step_idx >= num_steps - 1:
            stage = "terminal"
            ctrl_state = "TERMINAL"
        elif self._recovery_steps_remaining > 0 or excessive_force:
            if self._recovery_steps_remaining == 0:
                self._recovery_cycles_used += 1
                if self._recovery_cycles_used > self.max_recovery_cycles:
                    return self._reject(q_arr, "recovery_budget_exceeded")
                self._recovery_steps_remaining = self.recovery_steps_per_cycle - 1
            else:
                self._recovery_steps_remaining -= 1
            stage = "recovery"
            ctrl_state = "RECOVERY_RETRACT"
            altitude_hold_active = True
            dx_ee = np.array([0.0, 0.0, self.z_step_limit_m], dtype=np.float32)
        elif not fine_aligned and float(tip[2]) < (hz + self.min_safe_approach_clearance_m):
            stage = "recovery"
            ctrl_state = "ALTITUDE_SAFETY_LIFT"
            altitude_hold_active = True
            dx_ee = np.array([0.0, 0.0, self.z_step_limit_m], dtype=np.float32)
        elif not coarse_aligned:
            if alt_err > self.altitude_error_abort_m:
                return self._reject(q_arr, f"altitude_droop_error_exceeded: {alt_err:.4f}m")
            stage = "approach"
            ctrl_state = "XY_APPROACH_ALTITUDE_HOLD"
            altitude_hold_active = True
            dx_xy = self._compute_xy_delta(err_xy, vel[:2], dt_s)
            dz = self._compute_z_hold_delta(z_approach, float(tip[2]), float(vel[2]), dt_s)
            dx_ee = np.array([dx_xy[0], dx_xy[1], dz], dtype=np.float32)
        elif in_contact and not fine_aligned:
            stage = "contact"
            ctrl_state = "CONTACT_RETRACT_AND_ALIGN"
            altitude_hold_active = True
            dx_xy = self._compute_xy_delta(err_xy, vel[:2], dt_s)
            dz = max(0.0, self._compute_z_hold_delta(z_fine_hover, float(tip[2]), float(vel[2]), dt_s))
            dx_ee = np.array([dx_xy[0], dx_xy[1], dz], dtype=np.float32)
        elif fine_aligned and lat_settled and sensor_valid and float(tip[2]) <= z_fine_hover + 0.003:
            stage = "insertion"
            ctrl_state = "PRECISION_INSERTION"
            insertion_allowed = True
            dx_xy = self._compute_xy_delta(err_xy, vel[:2], dt_s)
            dx_ee = np.array([dx_xy[0], dx_xy[1], -self.insertion_step_m], dtype=np.float32)
        else:
            stage = "alignment"
            ctrl_state = "FINE_ALIGNMENT_ALTITUDE_HOLD"
            altitude_hold_active = True
            dx_xy = self._compute_xy_delta(err_xy, vel[:2], dt_s)
            dz = self._compute_z_hold_delta(z_fine_hover, float(tip[2]), float(vel[2]), dt_s)
            dx_ee = np.array([dx_xy[0], dx_xy[1], dz], dtype=np.float32)

        if jacobian is None:
            _, J = compute_franka_7dof_peg_tip_fk_and_jacobian(q_arr, tip_offset_local_m=self.tip_offset_local_m)
        else:
            J = np.asarray(jacobian, dtype=np.float32)

        dq_raw, min_sv, rej = compute_dls_ik_step(
            J, dx_ee, damping=self.damping, min_sv_threshold=self.min_sv_threshold
        )
        if dq_raw is None or rej is not None:
            return self._reject(q_arr, rej or "ik_rejected", min_sv=min_sv)

        rep_vel, rep_active = self._compute_joint_limit_repulsion(q_arr)
        if (rep_active or self.nullspace_posture_gain > 0.0) and ctrl_state != "TERMINAL":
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

        # Restored lag-bounded self._q_ref integration (matches v1 PD lead behavior).
        if self._q_ref is None:
            self._q_ref = q_arr.copy()
            q_ref_lag_max = 0.0
        else:
            lag = np.clip(
                self._q_ref - q_arr,
                -self.q_ref_lag_limit_rad,
                self.q_ref_lag_limit_rad,
            )
            self._q_ref = q_arr + lag
            q_ref_lag_max = float(np.max(np.abs(lag)))

        q_unclipped = self._q_ref + dq_cmd * float(dt_s)
        q_target = np.clip(q_unclipped, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD).astype(np.float32)
        if not np.allclose(q_target, q_unclipped, atol=1e-7):
            clip_reasons.append("joint_position_limit")
        self._prev_dq = ((q_target - self._q_ref) / float(dt_s)).astype(np.float32)
        self._q_ref = q_target.copy()

        min_margin = float(
            np.min(np.minimum(q_target - FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD - q_target))
        )
        return ControllerV21StepResult(
            controller_version=CONTROLLER_V2_1_VERSION,
            q_target=q_target,
            task_stage=stage,
            operational_mode=self.STAGE_TO_MODE[stage],
            controller_state=ctrl_state,
            rejected=False,
            rejection_reason=None,
            clipped=len(clip_reasons) > 0,
            clip_reasons=tuple(clip_reasons),
            min_singular_value=min_sv,
            radial_alignment_error_m=round(radial_err, 6),
            target_altitude_m=round(z_target, 6),
            altitude_error_m=round(alt_err, 6),
            commanded_cartesian_delta_m=(
                round(float(dx_ee[0]), 6),
                round(float(dx_ee[1]), 6),
                round(float(dx_ee[2]), 6),
            ),
            altitude_hold_active=altitude_hold_active,
            insertion_allowed=insertion_allowed,
            recovery_cycles_used=self._recovery_cycles_used,
            q_ref_lag_max_rad=round(q_ref_lag_max, 6),
            joint_limit_repulsion_active=rep_active,
            min_joint_limit_margin_rad=round(min_margin, 6),
            fine_alignment_threshold_m=self.fine_alignment_threshold_m,
            coarse_alignment_threshold_m=self.coarse_alignment_threshold_m,
        )

    def compute_action(
        self,
        *,
        step_idx: int,
        num_steps: int,
        q_curr: np.ndarray,
        hole_center_xyz: Tuple[float, float, float],
        contact_force_n: Optional[np.ndarray],
        action_scale: float = 0.015,
        dt_s: float = 0.01,
        jacobian: Optional[np.ndarray] = None,
        peg_tip_pos_m: Optional[np.ndarray] = None,
        peg_tip_velocity_m_s: Optional[np.ndarray] = None,
        contact_sensor_valid: bool = True,
    ) -> Tuple[np.ndarray, str, int]:
        res = self.compute_safe_action(
            step_idx=step_idx,
            num_steps=num_steps,
            q_curr=q_curr,
            hole_center_xyz=hole_center_xyz,
            contact_force_n=contact_force_n,
            action_scale=action_scale,
            dt_s=dt_s,
            jacobian=jacobian,
            peg_tip_pos_m=peg_tip_pos_m,
            peg_tip_velocity_m_s=peg_tip_velocity_m_s,
            contact_sensor_valid=contact_sensor_valid,
        )
        if res.rejected:
            raise ValueError(f"ControllerV21 rejected action: {res.rejection_reason}")
        return res.q_target, res.task_stage, res.operational_mode
