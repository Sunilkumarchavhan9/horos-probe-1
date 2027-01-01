"""Phase 2.3AC.8 — Full-episode qualification spec, thresholds, and abort telemetry builder.

Offline specification only: never writes to remote volumes or qualified dataset directories.
Missing/unverified thresholds are explicitly tagged ``REQUIRES_OWNER_APPROVAL`` rather than
invented.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from probe1_3d.franka_peginhole_controller import (
    FRANKA_JOINT_LOWER_RAD,
    FRANKA_JOINT_UPPER_RAD,
)
from probe1_world_model.phase21_episode_collector import (
    CONTROLLER_V2_1_COMMIT,
    CONTROLLER_V2_1_EXPECTED_SHA256,
    CONTROLLER_VERSION_V2_1,
)

QUALIFICATION_TARGET_EPISODE_ID = "p16_nominal_approach_v2_01"
QUALIFICATION_JOB_ID_PROPOSAL = "phase23ac9-v21-full-ep-01"
DIAGNOSTIC_TELEMETRY_SUBDIR = "diagnostics/phase23ac9_v21_telemetry"
QUALIFIED_DATASET_DIR_NAME = "datasets"


@dataclass(frozen=True)
class FullEpisodeQualificationSpec:
    """Geometry- and hardware-derived qualification contract for v2.1 full episodes."""

    episode_id: str = QUALIFICATION_TARGET_EPISODE_ID
    controller_version: str = CONTROLLER_VERSION_V2_1
    controller_commit: str = CONTROLLER_V2_1_COMMIT
    controller_implementation_sha256: str = CONTROLLER_V2_1_EXPECTED_SHA256
    max_control_steps: int = 400
    substeps_per_control: int = 5
    max_physics_substeps: int = 2000
    max_observation_frames: int = 80
    hole_clearance_m: float = 0.00045
    hole_mouth_z_m: float = 0.035
    hole_depth_m: float = 0.035
    peg_radius_m: float = 0.010
    hole_radius_m: float = 0.01045
    max_radial_divergence_m: float = 0.10
    joint_limit_soft_margin_rad: float = 0.15
    control_dt_s: float = 0.01
    # Stability / duration / stage parameters for Phase 2.3AC.10 integrated gates.
    min_stable_insertion_frames: int = 5
    sustained_force_min_duration_s: float = 0.02
    # Thresholds without a canonical prior spec remain REQUIRES_OWNER_APPROVAL (None = unapproved).
    min_required_insertion_depth_m: Optional[float] = None
    approved_min_stable_insertion_frames: Optional[int] = None
    max_allowed_contact_force_n: Optional[float] = None
    approved_sustained_force_min_duration_s: Optional[float] = None
    max_allowed_peak_contact_force_n: Optional[float] = None
    max_allowed_force_impulse_ns: Optional[float] = None
    max_allowed_altitude_error_m: Optional[float] = None
    approved_stage_altitude_error_limits_m: Optional[Dict[str, float]] = None
    # Proposed (unapproved) values derived in Phase 2.3AC.9 from geometry, controller params, and ep01/v2.1 data.
    # Peak contact force (N) is explicitly distinct from accumulated force-magnitude integral (N*s).
    proposed_min_required_insertion_depth_m: float = 0.0175
    proposed_max_allowed_contact_force_n: float = 25.0
    proposed_max_allowed_peak_contact_force_n: float = 50.0
    proposed_max_allowed_force_impulse_ns: Optional[float] = None
    proposed_max_allowed_altitude_error_m: float = 0.050
    max_allowed_recovery_cycles: int = 5
    training_permitted: int = 0
    diagnostic_telemetry_subdir: str = DIAGNOSTIC_TELEMETRY_SUBDIR

    def owner_approval_pending_thresholds(self) -> List[str]:
        pending: List[str] = []
        if self.min_required_insertion_depth_m is None:
            pending.append("min_required_insertion_depth_m")
        if self.approved_min_stable_insertion_frames is None:
            pending.append("approved_min_stable_insertion_frames")
        if self.max_allowed_contact_force_n is None:
            pending.append("max_allowed_contact_force_n")
        if self.approved_sustained_force_min_duration_s is None:
            pending.append("approved_sustained_force_min_duration_s")
        if self.max_allowed_peak_contact_force_n is None:
            pending.append("max_allowed_peak_contact_force_n")
        if self.max_allowed_force_impulse_ns is None:
            pending.append("max_allowed_force_impulse_ns")
        if (
            self.max_allowed_altitude_error_m is None
            and self.approved_stage_altitude_error_limits_m is None
        ):
            pending.append("max_allowed_altitude_error_m")
        return pending

    def proposed_thresholds_summary(self) -> Dict[str, Dict[str, Any]]:
        return {
            "min_required_insertion_depth_m": {
                "proposed_value": self.proposed_min_required_insertion_depth_m,
                "unit": "m",
                "status": "REQUIRES_OWNER_APPROVAL",
                "derivation": "0.5 * HoleFixtureSpec.hole_depth_m (0.035 m)",
            },
            "max_allowed_contact_force_n": {
                "proposed_value": self.proposed_max_allowed_contact_force_n,
                "unit": "N",
                "status": "REQUIRES_OWNER_APPROVAL",
                "derivation": "Existing controller excessive_force_threshold_n (25.0 N); 2.56x above ep01 p95 (9.77 N); sustained-force limit distinct from peak force and impulse",
            },
            "max_allowed_peak_contact_force_n": {
                "proposed_value": self.proposed_max_allowed_peak_contact_force_n,
                "unit": "N",
                "status": "REQUIRES_OWNER_APPROVAL",
                "derivation": "Heuristic 2.0x sustained proposal (50.0 N); instantaneous peak ceiling in N, distinct from force impulse (N*s)",
            },
            "max_allowed_force_impulse_ns": {
                "proposed_value": self.proposed_max_allowed_force_impulse_ns,
                "unit": "N*s",
                "status": "REQUIRES_OWNER_APPROVAL",
                "derivation": "No numeric proposal yet; metric is accumulated force-magnitude integral sum(||F_i|| * dt_i), distinct from peak force (N) and net vector impulse",
            },
            "max_allowed_altitude_error_m": {
                "proposed_value": self.proposed_max_allowed_altitude_error_m,
                "unit": "m",
                "status": "REQUIRES_OWNER_APPROVAL",
                "derivation": "Existing v2.1 altitude_error_abort_m (0.050 m) applied post initial descent",
            },
        }

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["owner_approval_pending"] = self.owner_approval_pending_thresholds()
        d["proposed_thresholds"] = self.proposed_thresholds_summary()
        return d


def check_insertion_depth(
    peg_tip_z_m: float,
    *,
    hole_mouth_z_m: float = 0.035,
    hole_depth_m: float = 0.035,
    min_required_depth_m: float,
) -> Dict[str, Any]:
    """Fail-closed insertion-depth check based on physical hole geometry."""
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in (peg_tip_z_m, hole_mouth_z_m, hole_depth_m, min_required_depth_m)):
        return {"valid": False, "passed": False, "reason": "invalid_or_nonfinite_measurement"}
    depth = float(hole_mouth_z_m) - float(peg_tip_z_m)
    if depth > float(hole_depth_m) + 1e-4:
        return {"valid": False, "passed": False, "depth_m": round(depth, 6), "reason": "floor_over_penetration"}
    passed = depth >= float(min_required_depth_m)
    return {
        "valid": True,
        "passed": passed,
        "depth_m": round(depth, 6),
        "threshold_m": float(min_required_depth_m),
        "reason": None if passed else "insufficient_insertion_depth",
    }


def check_contact_force(
    contact_force_n: Optional[List[float]],
    *,
    max_allowed_force_n: float,
) -> Dict[str, Any]:
    """Fail-closed Cartesian contact-force norm check (distinct from joint torque limits)."""
    if not isinstance(contact_force_n, (list, tuple)) or len(contact_force_n) != 3:
        return {"valid": False, "passed": False, "reason": "missing_or_invalid_contact_force"}
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in contact_force_n):
        return {"valid": False, "passed": False, "reason": "nonfinite_contact_force"}
    norm_n = math.sqrt(sum(float(v) * float(v) for v in contact_force_n))
    passed = norm_n <= float(max_allowed_force_n)
    return {
        "valid": True,
        "passed": passed,
        "force_norm_n": round(norm_n, 6),
        "threshold_n": float(max_allowed_force_n),
        "reason": None if passed else "contact_force_exceeded",
    }


def check_altitude_error(
    peg_tip_z_m: float,
    target_z_m: float,
    *,
    max_allowed_error_m: float,
) -> Dict[str, Any]:
    """Fail-closed vertical altitude-tracking error check."""
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in (peg_tip_z_m, target_z_m, max_allowed_error_m)):
        return {"valid": False, "passed": False, "reason": "invalid_or_nonfinite_altitude"}
    err_m = abs(float(peg_tip_z_m) - float(target_z_m))
    passed = err_m <= float(max_allowed_error_m)
    return {
        "valid": True,
        "passed": passed,
        "altitude_error_m": round(err_m, 6),
        "threshold_m": float(max_allowed_error_m),
        "reason": None if passed else "altitude_error_exceeded",
    }


PHASE23AC8_QUALIFICATION_SPEC = FullEpisodeQualificationSpec()


def resolve_diagnostic_artifact_path(base_dir: Path, job_id: str) -> Path:
    """Resolve an isolated diagnostic telemetry destination outside ``datasets/``."""
    candidate = base_dir / DIAGNOSTIC_TELEMETRY_SUBDIR / f"{job_id}_telemetry.json"
    if QUALIFIED_DATASET_DIR_NAME in candidate.parts:
        raise ValueError(f"Diagnostic telemetry must never be written under {QUALIFIED_DATASET_DIR_NAME!r}/: {candidate}")
    return candidate


def build_diagnostic_telemetry_record(
    *,
    experiment_id: str,
    episode_id: str,
    controller_version: str,
    controller_commit: str,
    controller_implementation_sha256: str,
    step_idx: int,
    physics_substep_count: int,
    q_rad: List[float],
    dq_rad_s: List[float],
    q_target_rad: List[float],
    applied_torque_nm: Optional[List[float]],
    contact_force_n: Optional[List[float]],
    peg_tip_position_m: List[float],
    hole_relative_position_m: List[float],
    task_stage: str,
    safety_events: Optional[List[str]] = None,
    is_abort_frame: bool = False,
) -> Dict[str, Any]:
    """Build one complete auditable per-step or abort-frame diagnostic record."""
    if len(q_rad) != 7 or len(dq_rad_s) != 7 or len(q_target_rad) != 7:
        raise ValueError("q_rad, dq_rad_s, and q_target_rad must each contain 7 joint values.")
    lower_margins = [round(float(q_rad[i]) - float(FRANKA_JOINT_LOWER_RAD[i]), 6) for i in range(7)]
    upper_margins = [round(float(FRANKA_JOINT_UPPER_RAD[i]) - float(q_rad[i]), 6) for i in range(7)]
    min_margins = [min(lower_margins[i], upper_margins[i]) for i in range(7)]
    radial_err = round(float(math.hypot(float(hole_relative_position_m[0]), float(hole_relative_position_m[1]))), 6)
    insertion_depth = round(float(PHASE23AC8_QUALIFICATION_SPEC.hole_mouth_z_m - float(peg_tip_position_m[2])), 6)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "episode_id": episode_id,
        "controller_version": controller_version,
        "controller_commit": controller_commit,
        "controller_implementation_sha256": controller_implementation_sha256,
        "control_step_idx": int(step_idx),
        "physics_substep_count": int(physics_substep_count),
        "q_rad": [float(v) for v in q_rad],
        "dq_rad_s": [float(v) for v in dq_rad_s],
        "q_target_rad": [float(v) for v in q_target_rad],
        "joint_lower_margin_rad": lower_margins,
        "joint_upper_margin_rad": upper_margins,
        "joint_min_margin_rad": min_margins,
        "min_joint_margin_rad": min(min_margins),
        "applied_torque_nm": [float(v) for v in applied_torque_nm] if applied_torque_nm is not None else None,
        "contact_force_n": [float(v) for v in contact_force_n] if contact_force_n is not None else None,
        "peg_tip_position_m": [float(v) for v in peg_tip_position_m],
        "hole_relative_position_m": [float(v) for v in hole_relative_position_m],
        "radial_error_m": radial_err,
        "peg_tip_altitude_m": float(peg_tip_position_m[2]),
        "insertion_depth_m": insertion_depth,
        "task_stage": str(task_stage),
        "safety_events": list(safety_events or []),
        "is_abort_frame": bool(is_abort_frame),
    }


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_qualification_thresholds(spec: FullEpisodeQualificationSpec) -> Dict[str, Any]:
    """Validate all configured safety thresholds before running qualification gates."""
    errors: List[str] = []
    positive_required = [
        ("hole_clearance_m", spec.hole_clearance_m),
        ("hole_depth_m", spec.hole_depth_m),
        ("peg_radius_m", spec.peg_radius_m),
        ("hole_radius_m", spec.hole_radius_m),
        ("control_dt_s", spec.control_dt_s),
        ("sustained_force_min_duration_s", spec.sustained_force_min_duration_s),
        ("proposed_min_required_insertion_depth_m", spec.proposed_min_required_insertion_depth_m),
        ("proposed_max_allowed_contact_force_n", spec.proposed_max_allowed_contact_force_n),
        ("proposed_max_allowed_peak_contact_force_n", spec.proposed_max_allowed_peak_contact_force_n),
        ("proposed_max_allowed_altitude_error_m", spec.proposed_max_allowed_altitude_error_m),
    ]
    for name, val in positive_required:
        if not _is_finite_number(val) or float(val) <= 0.0:
            errors.append(f"{name} must be finite and > 0, got {val!r}")

    if not isinstance(spec.min_stable_insertion_frames, int) or isinstance(spec.min_stable_insertion_frames, bool) or spec.min_stable_insertion_frames < 1:
        errors.append(f"min_stable_insertion_frames must be int >= 1, got {spec.min_stable_insertion_frames!r}")

    if _is_finite_number(spec.hole_radius_m) and _is_finite_number(spec.peg_radius_m):
        if float(spec.hole_radius_m) <= float(spec.peg_radius_m):
            errors.append("hole_radius_m must exceed peg_radius_m")

    optional_positive = [
        ("min_required_insertion_depth_m", spec.min_required_insertion_depth_m),
        ("max_allowed_contact_force_n", spec.max_allowed_contact_force_n),
        ("approved_sustained_force_min_duration_s", spec.approved_sustained_force_min_duration_s),
        ("max_allowed_peak_contact_force_n", spec.max_allowed_peak_contact_force_n),
        ("max_allowed_force_impulse_ns", spec.max_allowed_force_impulse_ns),
        ("proposed_max_allowed_force_impulse_ns", spec.proposed_max_allowed_force_impulse_ns),
        ("max_allowed_altitude_error_m", spec.max_allowed_altitude_error_m),
    ]
    for name, val in optional_positive:
        if val is not None and (not _is_finite_number(val) or float(val) <= 0.0):
            errors.append(f"{name} must be finite and > 0 when set, got {val!r}")

    if spec.approved_min_stable_insertion_frames is not None and (
        not isinstance(spec.approved_min_stable_insertion_frames, int)
        or isinstance(spec.approved_min_stable_insertion_frames, bool)
        or spec.approved_min_stable_insertion_frames < 1
    ):
        errors.append(
            f"approved_min_stable_insertion_frames must be int >= 1 when set, got {spec.approved_min_stable_insertion_frames!r}"
        )

    if spec.approved_stage_altitude_error_limits_m is not None:
        if not isinstance(spec.approved_stage_altitude_error_limits_m, dict) or not spec.approved_stage_altitude_error_limits_m:
            errors.append("approved_stage_altitude_error_limits_m must be a non-empty dict when set")
        else:
            for stage_name, lim in spec.approved_stage_altitude_error_limits_m.items():
                if not isinstance(stage_name, str) or not stage_name.strip():
                    errors.append(f"invalid stage key in approved_stage_altitude_error_limits_m: {stage_name!r}")
                if not _is_finite_number(lim) or float(lim) <= 0.0:
                    errors.append(
                        f"approved_stage_altitude_error_limits_m[{stage_name!r}] must be finite and > 0, got {lim!r}"
                    )

    if (
        spec.min_required_insertion_depth_m is not None
        and _is_finite_number(spec.min_required_insertion_depth_m)
        and _is_finite_number(spec.hole_depth_m)
        and float(spec.min_required_insertion_depth_m) > float(spec.hole_depth_m)
    ):
        errors.append("min_required_insertion_depth_m cannot exceed hole_depth_m")

    if (
        spec.max_allowed_contact_force_n is not None
        and spec.max_allowed_peak_contact_force_n is not None
        and _is_finite_number(spec.max_allowed_contact_force_n)
        and _is_finite_number(spec.max_allowed_peak_contact_force_n)
        and float(spec.max_allowed_peak_contact_force_n) < float(spec.max_allowed_contact_force_n)
    ):
        errors.append("max_allowed_peak_contact_force_n cannot be less than max_allowed_contact_force_n")

    return {"valid": len(errors) == 0, "errors": errors}


# Actual V2.1 controller stage vocabulary (matches FrankaPegInHoleControllerV21.STAGE_TO_MODE).
ACTUAL_V21_TASK_STAGES = (
    "approach",
    "alignment",
    "contact",
    "insertion",
    "recovery",
    "terminal",
)

# Proposed (UNAPPROVED) stage-aware altitude-error limits (m).
# Distinct from controller abort limit (0.050 m) and never active without owner approval.
DEFAULT_STAGE_ALTITUDE_ERROR_LIMITS_M: Dict[str, float] = {
    "approach": 0.050,
    "alignment": 0.020,
    "contact": 0.015,
    "insertion": 0.015,
    "recovery": 0.050,
    "terminal": 0.050,
}


def validate_timestamp_sequence(frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate monotonic simulation timestamps and explicit positive per-frame dt_s."""
    if not frames:
        return {"valid": False, "errors": ["empty telemetry frame sequence"]}
    errors: List[str] = []
    prev_ts: Optional[int] = None
    for idx, f in enumerate(frames):
        ts = f.get("timestamp_ns")
        if ts is None or isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(float(ts)):
            errors.append(f"frame {idx}: missing or invalid timestamp_ns={ts!r}")
            continue
        ts_int = int(ts)
        if prev_ts is not None:
            if ts_int == prev_ts:
                errors.append(f"frame {idx}: duplicate timestamp_ns={ts_int}")
            elif ts_int < prev_ts:
                errors.append(f"frame {idx}: non-increasing timestamp_ns={ts_int} < {prev_ts}")
        dt_val = f.get("dt_s")
        if dt_val is None or not _is_finite_number(dt_val) or float(dt_val) <= 0.0:
            errors.append(f"frame {idx}: missing or invalid dt_s={dt_val!r}")
        elif prev_ts is not None and ts_int > prev_ts:
            expected_dt = float(ts_int - prev_ts) * 1e-9
            if abs(float(dt_val) - expected_dt) > 1e-6:
                errors.append(
                    f"frame {idx}: dt_s={float(dt_val):.6f} disagrees with timestamp delta {expected_dt:.6f}"
                )
        prev_ts = ts_int
    return {"valid": len(errors) == 0, "errors": errors}


def _gate_result(
    name: str,
    status: str,
    *,
    measured_value: Any,
    threshold: Any,
    units: str,
    samples_evaluated: int,
    reason: Optional[str],
    owner_approval_pending: bool,
) -> Dict[str, Any]:
    return {
        "gate_name": name,
        "status": status,
        "measured_value": measured_value,
        "threshold": threshold,
        "units": units,
        "samples_evaluated": int(samples_evaluated),
        "reason": reason,
        "owner_approval_pending": bool(owner_approval_pending),
    }


def _eval_insertion_depth_gate(
    frames: List[Dict[str, Any]],
    spec: FullEpisodeQualificationSpec,
) -> Dict[str, Any]:
    """Evaluate insertion depth + radial clearance + explicit orientation + consecutive-frame stability."""
    depth_approved = spec.min_required_insertion_depth_m is not None
    frames_approved = spec.approved_min_stable_insertion_frames is not None
    pending = not (depth_approved and frames_approved)
    threshold_m = (
        float(spec.min_required_insertion_depth_m)
        if depth_approved
        else None
    )
    req_frames = (
        int(spec.approved_min_stable_insertion_frames)
        if frames_approved
        else None
    )
    if pending:
        missing_approvals = []
        if not depth_approved:
            missing_approvals.append("min_required_insertion_depth_m")
        if not frames_approved:
            missing_approvals.append("approved_min_stable_insertion_frames")
        return _gate_result(
            "insertion_depth_gate",
            "REQUIRES_OWNER_APPROVAL",
            measured_value=None,
            threshold={
                "min_depth_m": threshold_m,
                "max_radial_clearance_m": spec.hole_clearance_m,
                "min_consecutive_frames": req_frames,
            },
            units="m",
            samples_evaluated=len(frames),
            reason=f"unapproved threshold(s): {', '.join(missing_approvals)}",
            owner_approval_pending=True,
        )
    if not frames:
        return _gate_result(
            "insertion_depth_gate",
            "BLOCKED_MISSING_TELEMETRY",
            measured_value=None,
            threshold=threshold_m,
            units="m",
            samples_evaluated=0,
            reason="no telemetry frames provided for insertion evaluation",
            owner_approval_pending=False,
        )
    assert threshold_m is not None and req_frames is not None
    max_depth = -math.inf
    consecutive_valid = 0
    max_consecutive_valid = 0
    for idx, f in enumerate(frames):
        pt = f.get("peg_tip_position_m")
        hr = f.get("hole_relative_position_m")
        if (
            not isinstance(pt, (list, tuple))
            or len(pt) != 3
            or not all(_is_finite_number(v) for v in pt)
        ):
            return _gate_result(
                "insertion_depth_gate",
                "BLOCKED_MISSING_TELEMETRY",
                measured_value=None,
                threshold=threshold_m,
                units="m",
                samples_evaluated=idx,
                reason="missing or nonfinite peg_tip_position_m",
                owner_approval_pending=False,
            )
        if (
            not isinstance(hr, (list, tuple))
            or len(hr) < 2
            or not all(_is_finite_number(v) for v in hr[:2])
        ):
            return _gate_result(
                "insertion_depth_gate",
                "BLOCKED_MISSING_TELEMETRY",
                measured_value=None,
                threshold=threshold_m,
                units="m",
                samples_evaluated=idx,
                reason="missing or nonfinite hole_relative_position_m (geometry required)",
                owner_approval_pending=False,
            )
        orient_val = f.get("peg_pointing_down_in_world")
        if not isinstance(orient_val, bool):
            return _gate_result(
                "insertion_depth_gate",
                "BLOCKED_MISSING_TELEMETRY",
                measured_value=None,
                threshold=threshold_m,
                units="m",
                samples_evaluated=idx,
                reason=f"frame {idx}: missing or non-boolean peg_pointing_down_in_world",
                owner_approval_pending=False,
            )
        orient_ok = orient_val is True
        depth_chk = check_insertion_depth(
            float(pt[2]),
            hole_mouth_z_m=spec.hole_mouth_z_m,
            hole_depth_m=spec.hole_depth_m,
            min_required_depth_m=threshold_m,
        )
        if not depth_chk["valid"]:
            return _gate_result(
                "insertion_depth_gate",
                "FAIL",
                measured_value=depth_chk.get("depth_m"),
                threshold=threshold_m,
                units="m",
                samples_evaluated=idx + 1,
                reason=str(depth_chk.get("reason")),
                owner_approval_pending=False,
            )
        depth_m = float(depth_chk["depth_m"])
        max_depth = max(max_depth, depth_m)
        radial_err = math.hypot(float(hr[0]), float(hr[1]))
        if depth_chk["passed"] and radial_err <= spec.hole_clearance_m and orient_ok:
            consecutive_valid += 1
            max_consecutive_valid = max(max_consecutive_valid, consecutive_valid)
        else:
            consecutive_valid = 0

    if max_consecutive_valid >= req_frames:
        return _gate_result(
            "insertion_depth_gate",
            "PASS",
            measured_value={
                "max_depth_m": round(max_depth, 6),
                "max_consecutive_valid_frames": max_consecutive_valid,
            },
            threshold={
                "min_depth_m": threshold_m,
                "max_radial_clearance_m": spec.hole_clearance_m,
                "min_consecutive_frames": req_frames,
            },
            units="m",
            samples_evaluated=len(frames),
            reason=None,
            owner_approval_pending=False,
        )
    return _gate_result(
        "insertion_depth_gate",
        "FAIL",
        measured_value={
            "max_depth_m": round(max_depth, 6),
            "max_consecutive_valid_frames": max_consecutive_valid,
        },
        threshold={
            "min_depth_m": threshold_m,
            "max_radial_clearance_m": spec.hole_clearance_m,
            "min_consecutive_frames": req_frames,
        },
        units="m",
        samples_evaluated=len(frames),
        reason="insufficient_stable_insertion_depth_or_alignment",
        owner_approval_pending=False,
    )


def _eval_contact_force_gates(
    frames: List[Dict[str, Any]],
    spec: FullEpisodeQualificationSpec,
    report: Dict[str, Any],
) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Evaluate peak force (N), sustained force duration (s), and accumulated force-magnitude integral (N*s).

    Unapproved thresholds never return PASS. Explicit per-frame ``dt_s`` is required
    for sustained-duration and force-magnitude integral calculations (no silent fallback
    to ``spec.control_dt_s``).
    """
    sus_limit_approved = spec.max_allowed_contact_force_n is not None
    sus_dur_approved = spec.approved_sustained_force_min_duration_s is not None
    pending_sus = not (sus_limit_approved and sus_dur_approved)
    pending_peak = spec.max_allowed_peak_contact_force_n is None
    pending_imp = spec.max_allowed_force_impulse_ns is None

    sustained_limit_n = float(spec.max_allowed_contact_force_n) if sus_limit_approved else None
    sustained_dur_s = float(spec.approved_sustained_force_min_duration_s) if sus_dur_approved else None
    peak_limit_n = float(spec.max_allowed_peak_contact_force_n) if not pending_peak else None

    if not frames:
        empty = lambda n, th, u, p: _gate_result(
            n,
            "REQUIRES_OWNER_APPROVAL" if p else "BLOCKED_MISSING_TELEMETRY",
            measured_value=None,
            threshold=th,
            units=u,
            samples_evaluated=0,
            reason=(
                "owner approval required for threshold"
                if p
                else "no telemetry frames provided for contact-force evaluation"
            ),
            owner_approval_pending=p,
        )
        return (
            empty("contact_force_peak_gate", peak_limit_n, "N", pending_peak),
            empty(
                "contact_force_sustained_gate",
                {"limit_n": sustained_limit_n, "min_duration_s": sustained_dur_s},
                "N",
                pending_sus,
            ),
            empty("contact_force_impulse_gate", spec.max_allowed_force_impulse_ns, "N*s", pending_imp),
        )

    norms: List[float] = []
    peak_candidates: List[float] = []
    dts: List[float] = []
    missing_dt_idx: Optional[int] = None
    missing_dt_reason: Optional[str] = None
    for idx, f in enumerate(frames):
        sub_samples = f.get("substep_contact_forces")
        if isinstance(sub_samples, list) and len(sub_samples) > 0:
            for s_idx, sub in enumerate(sub_samples):
                scf = sub.get("contact_force_n") if isinstance(sub, dict) else None
                if not isinstance(scf, (list, tuple)) or len(scf) != 3 or not all(_is_finite_number(v) for v in scf):
                    blocked = lambda n, th, u, p: _gate_result(
                        n, "BLOCKED_MISSING_TELEMETRY", measured_value=None, threshold=th, units=u,
                        samples_evaluated=len(norms),
                        reason=f"frame {idx} substep {s_idx}: missing or invalid contact_force_n",
                        owner_approval_pending=p,
                    )
                    return (
                        blocked("contact_force_peak_gate", peak_limit_n, "N", pending_peak),
                        blocked(
                            "contact_force_sustained_gate",
                            {"limit_n": sustained_limit_n, "min_duration_s": sustained_dur_s},
                            "N",
                            pending_sus,
                        ),
                        blocked("contact_force_impulse_gate", spec.max_allowed_force_impulse_ns, "N*s", pending_imp),
                    )
                sub_norm = math.sqrt(sum(float(v) * float(v) for v in scf))
                norms.append(sub_norm)
                peak_candidates.append(sub_norm)
                # Preserve individual wall-filter load peaks so opposing walls cannot cancel out.
                pf_norms = sub.get("per_filter_norms_n")
                if isinstance(pf_norms, list) and pf_norms and all(_is_finite_number(v) for v in pf_norms):
                    peak_candidates.append(max(float(v) for v in pf_norms))
                if missing_dt_idx is None:
                    sdt = sub.get("dt_s")
                    if sdt is None or not _is_finite_number(sdt) or float(sdt) <= 0.0:
                        missing_dt_idx = len(norms) - 1
                        missing_dt_reason = f"frame {idx} substep {s_idx}: missing or invalid explicit dt_s={sdt!r}"
                    else:
                        dts.append(float(sdt))
            continue

        cf = f.get("contact_force_n")
        if not isinstance(cf, (list, tuple)) or len(cf) != 3 or not all(_is_finite_number(v) for v in cf):
            blocked = lambda n, th, u, p: _gate_result(
                n, "BLOCKED_MISSING_TELEMETRY", measured_value=None, threshold=th, units=u,
                samples_evaluated=idx, reason=f"frame {idx}: missing or invalid contact_force_n",
                owner_approval_pending=p,
            )
            return (
                blocked("contact_force_peak_gate", peak_limit_n, "N", pending_peak),
                blocked(
                    "contact_force_sustained_gate",
                    {"limit_n": sustained_limit_n, "min_duration_s": sustained_dur_s},
                    "N",
                    pending_sus,
                ),
                blocked("contact_force_impulse_gate", spec.max_allowed_force_impulse_ns, "N*s", pending_imp),
            )
        norm_n = math.sqrt(sum(float(v) * float(v) for v in cf))
        norms.append(norm_n)
        peak_candidates.append(norm_n)
        if missing_dt_idx is None:
            if "dt_s" not in f or not _is_finite_number(f.get("dt_s")) or float(f.get("dt_s")) <= 0.0:
                missing_dt_idx = idx
                missing_dt_reason = f"frame {idx}: missing or invalid explicit dt_s={f.get('dt_s')!r}"
            else:
                dts.append(float(f["dt_s"]))

    peak_n = max(peak_candidates)
    if pending_peak:
        peak_gate = _gate_result(
            "contact_force_peak_gate",
            "REQUIRES_OWNER_APPROVAL",
            measured_value=round(peak_n, 6),
            threshold=None,
            units="N",
            samples_evaluated=len(norms),
            reason="max_allowed_peak_contact_force_n is not owner-approved",
            owner_approval_pending=True,
        )
    else:
        assert peak_limit_n is not None
        peak_ok = peak_n <= peak_limit_n
        peak_gate = _gate_result(
            "contact_force_peak_gate",
            "PASS" if peak_ok else "FAIL",
            measured_value=round(peak_n, 6),
            threshold=peak_limit_n,
            units="N",
            samples_evaluated=len(norms),
            reason=None if peak_ok else "peak_contact_force_exceeded",
            owner_approval_pending=False,
        )

    if pending_sus:
        missing_sus = []
        if not sus_limit_approved:
            missing_sus.append("max_allowed_contact_force_n")
        if not sus_dur_approved:
            missing_sus.append("approved_sustained_force_min_duration_s")
        sustained_gate = _gate_result(
            "contact_force_sustained_gate",
            "REQUIRES_OWNER_APPROVAL",
            measured_value=None,
            threshold={"limit_n": sustained_limit_n, "min_duration_s": sustained_dur_s},
            units="N",
            samples_evaluated=len(norms),
            reason=f"unapproved threshold(s): {', '.join(missing_sus)}",
            owner_approval_pending=True,
        )
    elif missing_dt_idx is not None:
        sustained_gate = _gate_result(
            "contact_force_sustained_gate",
            "BLOCKED_MISSING_TELEMETRY",
            measured_value=None,
            threshold={"limit_n": sustained_limit_n, "min_duration_s": sustained_dur_s},
            units="N",
            samples_evaluated=missing_dt_idx,
            reason=missing_dt_reason,
            owner_approval_pending=False,
        )
    else:
        assert sustained_limit_n is not None and sustained_dur_s is not None
        cur_dur = 0.0
        max_dur = 0.0
        for fn, dt_i in zip(norms, dts):
            if fn > sustained_limit_n:
                cur_dur += dt_i
                max_dur = max(max_dur, cur_dur)
            else:
                cur_dur = 0.0
        sustained_violated = max_dur >= sustained_dur_s
        sustained_gate = _gate_result(
            "contact_force_sustained_gate",
            "FAIL" if sustained_violated else "PASS",
            measured_value={"max_contiguous_duration_s": round(max_dur, 6)},
            threshold={"limit_n": sustained_limit_n, "min_duration_s": sustained_dur_s},
            units="N",
            samples_evaluated=len(norms),
            reason="sustained_contact_force_exceeded" if sustained_violated else None,
            owner_approval_pending=False,
        )

    # Accumulated force-magnitude integral: sum(||F_i|| * dt_i) in N*s.
    # Distinct from net vector impulse ||sum(F_i * dt_i)|| and distinct from 50 N peak force.
    if missing_dt_idx is not None:
        imp_gate = _gate_result(
            "contact_force_impulse_gate",
            "BLOCKED_MISSING_TELEMETRY",
            measured_value=None,
            threshold=spec.max_allowed_force_impulse_ns,
            units="N*s",
            samples_evaluated=missing_dt_idx,
            reason=f"{missing_dt_reason}; required for accumulated force-magnitude integral sum(||F_i|| * dt_i)",
            owner_approval_pending=pending_imp,
        )
    else:
        total_impulse_ns = round(sum(fn * dt_i for fn, dt_i in zip(norms, dts)), 6)
        if pending_imp:
            imp_gate = _gate_result(
                "contact_force_impulse_gate",
                "REQUIRES_OWNER_APPROVAL",
                measured_value=total_impulse_ns,
                threshold=None,
                units="N*s",
                samples_evaluated=len(norms),
                reason="accumulated force-magnitude integral limit (N*s) not owner-approved; 50 N peak is not an impulse limit",
                owner_approval_pending=True,
            )
        else:
            imp_ok = total_impulse_ns <= float(spec.max_allowed_force_impulse_ns)
            imp_gate = _gate_result(
                "contact_force_impulse_gate",
                "PASS" if imp_ok else "FAIL",
                measured_value=total_impulse_ns,
                threshold=float(spec.max_allowed_force_impulse_ns),
                units="N*s",
                samples_evaluated=len(norms),
                reason=None if imp_ok else "contact_force_impulse_exceeded",
                owner_approval_pending=False,
            )
    imp_gate["metric_definition"] = "accumulated_force_magnitude_integral: sum(||F_i|| * dt_i)"
    return peak_gate, sustained_gate, imp_gate


def _eval_stage_aware_altitude_gate(
    frames: List[Dict[str, Any]],
    spec: FullEpisodeQualificationSpec,
) -> Dict[str, Any]:
    """Evaluate altitude tracking error strictly against owner-approved thresholds."""
    has_scalar = spec.max_allowed_altitude_error_m is not None
    has_stage_map = spec.approved_stage_altitude_error_limits_m is not None
    if not (has_scalar or has_stage_map):
        return _gate_result(
            "altitude_error_gate",
            "REQUIRES_OWNER_APPROVAL",
            measured_value=None,
            threshold=None,
            units="m",
            samples_evaluated=len(frames),
            reason="neither max_allowed_altitude_error_m nor approved_stage_altitude_error_limits_m is owner-approved; unapproved stage defaults cannot grant PASS",
            owner_approval_pending=True,
        )
    if not frames:
        return _gate_result(
            "altitude_error_gate",
            "BLOCKED_MISSING_TELEMETRY",
            measured_value=None,
            threshold=spec.approved_stage_altitude_error_limits_m if has_stage_map else float(spec.max_allowed_altitude_error_m),
            units="m",
            samples_evaluated=0,
            reason="no telemetry frames provided for altitude evaluation",
            owner_approval_pending=False,
        )
    max_err_by_stage: Dict[str, float] = {}
    for idx, f in enumerate(frames):
        stage = f.get("task_stage")
        if not isinstance(stage, str) or not stage.strip():
            return _gate_result(
                "altitude_error_gate",
                "BLOCKED_MISSING_TELEMETRY",
                measured_value=None,
                threshold=spec.approved_stage_altitude_error_limits_m if has_stage_map else float(spec.max_allowed_altitude_error_m),
                units="m",
                samples_evaluated=idx,
                reason=f"frame {idx}: missing task_stage required for stage-aware altitude check",
                owner_approval_pending=False,
            )
        pt = f.get("peg_tip_position_m")
        tgt_z = f.get("target_altitude_m")
        if (
            not isinstance(pt, (list, tuple))
            or len(pt) != 3
            or not _is_finite_number(pt[2])
            or not _is_finite_number(tgt_z)
        ):
            return _gate_result(
                "altitude_error_gate",
                "BLOCKED_MISSING_TELEMETRY",
                measured_value=None,
                threshold=spec.approved_stage_altitude_error_limits_m if has_stage_map else float(spec.max_allowed_altitude_error_m),
                units="m",
                samples_evaluated=idx,
                reason=f"frame {idx}: missing or nonfinite peg_tip_position_m[2] or target_altitude_m",
                owner_approval_pending=False,
            )
        if has_stage_map:
            assert spec.approved_stage_altitude_error_limits_m is not None
            if stage not in spec.approved_stage_altitude_error_limits_m:
                return _gate_result(
                    "altitude_error_gate",
                    "REQUIRES_OWNER_APPROVAL",
                    measured_value=None,
                    threshold=spec.approved_stage_altitude_error_limits_m,
                    units="m",
                    samples_evaluated=idx,
                    reason=f"unapproved stage altitude threshold for stage={stage!r}",
                    owner_approval_pending=True,
                )
            limit_m = float(spec.approved_stage_altitude_error_limits_m[stage])
        else:
            assert spec.max_allowed_altitude_error_m is not None
            limit_m = float(spec.max_allowed_altitude_error_m)
        chk = check_altitude_error(float(pt[2]), float(tgt_z), max_allowed_error_m=limit_m)
        err_m = float(chk["altitude_error_m"])
        max_err_by_stage[stage] = max(max_err_by_stage.get(stage, 0.0), err_m)
        if not chk["passed"]:
            return _gate_result(
                "altitude_error_gate",
                "FAIL",
                measured_value={"stage": stage, "altitude_error_m": err_m, "max_err_by_stage": max_err_by_stage},
                threshold=limit_m,
                units="m",
                samples_evaluated=idx + 1,
                reason=f"altitude_error_exceeded in stage={stage!r}",
                owner_approval_pending=False,
            )
    return _gate_result(
        "altitude_error_gate",
        "PASS",
        measured_value={"max_err_by_stage": {k: round(v, 6) for k, v in max_err_by_stage.items()}},
        threshold=spec.approved_stage_altitude_error_limits_m if has_stage_map else float(spec.max_allowed_altitude_error_m),
        units="m",
        samples_evaluated=len(frames),
        reason=None,
        owner_approval_pending=False,
    )


def evaluate_full_episode_qualification(
    report: Dict[str, Any],
    spec: FullEpisodeQualificationSpec = PHASE23AC8_QUALIFICATION_SPEC,
    *,
    telemetry_frames: Optional[List[Dict[str, Any]]] = None,
    require_telemetry_gates: bool = False,
) -> Dict[str, Any]:
    """Fail-closed qualification evaluator integrating all episode-level and per-frame safety gates."""
    checks: Dict[str, str] = {}
    failures: List[str] = []
    blocked_reasons: List[str] = []
    gates: List[Dict[str, Any]] = []

    th_val = validate_qualification_thresholds(spec)
    if not th_val["valid"]:
        gates.append(
            _gate_result(
                "threshold_config_validation",
                "BLOCKED_INVALID_THRESHOLD",
                measured_value=th_val["errors"],
                threshold="all configured thresholds valid and consistent",
                units="mixed",
                samples_evaluated=0,
                reason="; ".join(th_val["errors"]),
                owner_approval_pending=False,
            )
        )
        return {
            "verdict": "BLOCKED_INVALID_THRESHOLD",
            "hard_gates_passed": False,
            "failures": [],
            "blocked_reasons": th_val["errors"],
            "checks": {"threshold_config_validation": f"BLOCKED_INVALID_THRESHOLD: {th_val['errors']}"},
            "gates": gates,
            "owner_approval_pending": spec.owner_approval_pending_thresholds(),
        }

    def _check(name: str, passed: bool, reason: str = "") -> None:
        checks[name] = "PASS" if passed else f"FAIL: {reason}"
        if not passed:
            failures.append(f"{name}: {reason}")
        gates.append(
            _gate_result(
                name,
                "PASS" if passed else "FAIL",
                measured_value=passed,
                threshold=True,
                units="bool",
                samples_evaluated=1,
                reason=None if passed else reason,
                owner_approval_pending=False,
            )
        )

    _check(
        "controller_provenance",
        report.get("controller_version") == spec.controller_version
        and report.get("controller_implementation_sha256") == spec.controller_implementation_sha256,
        "controller_version or SHA-256 mismatch",
    )
    _check(
        "training_disabled",
        report.get("training_occurred") is False,
        "training_occurred must be False",
    )
    _check(
        "episode_steps_complete",
        report.get("completed_control_steps") == spec.max_control_steps
        and report.get("physics_substeps_executed") == spec.max_physics_substeps
        and report.get("observation_frame_count") == spec.max_observation_frames,
        "incomplete step/substep/observation counts",
    )
    pre = report.get("scene_integrity_pre") or {}
    post = report.get("scene_integrity_post") or {}
    _check(
        "scene_integrity_pre_and_post",
        pre.get("SCENE_INTEGRITY_VERIFIED") is True and post.get("SCENE_INTEGRITY_VERIFIED") is True,
        "pre or post SCENE_INTEGRITY_VERIFIED is not True",
    )
    _check(
        "no_abort_snapshot",
        report.get("abort_frame_snapshot") is None,
        "abort_frame_snapshot present",
    )
    shutdown_mode = report.get("shutdown_mode")
    _check(
        "shutdown_honestly_classified",
        shutdown_mode in ("GRACEFUL", "FORCED_EXIT", "SHUTDOWN_INCOMPLETE"),
        f"unrecognized shutdown_mode={shutdown_mode!r}",
    )
    shutdown_lifecycle_complete = shutdown_mode == "GRACEFUL"
    is_diagnostic_only = (
        report.get("diagnostic_mode") is True
        or (report.get("validation") or {}).get("verdict") == "DIAGNOSTIC_ONLY_NOT_DATASET"
    )
    if is_diagnostic_only:
        _check(
            "not_diagnostic_only_dataset",
            False,
            "diagnostic-only artifacts cannot qualify as datasets",
        )

    frames = telemetry_frames if telemetry_frames is not None else report.get("telemetry_frames")
    pending = spec.owner_approval_pending_thresholds()
    should_run_telemetry = (
        frames is not None
        or require_telemetry_gates
        or len(pending) == 0
    )

    timestamps_valid: Optional[bool] = None
    ts_errors: List[str] = []
    if isinstance(frames, list) and frames and all("timestamp_ns" in f for f in frames):
        ts_val = validate_timestamp_sequence(frames)
        timestamps_valid = bool(ts_val["valid"])
        ts_errors = list(ts_val["errors"])
        if not timestamps_valid:
            blocked_reasons.extend(ts_errors)
            checks["timestamp_sequence"] = f"BLOCKED_MISSING_TELEMETRY: {ts_errors[0]}"
            gates.append(
                _gate_result(
                    "timestamp_sequence",
                    "BLOCKED_MISSING_TELEMETRY",
                    measured_value=ts_errors,
                    threshold="strictly increasing timestamp_ns with matching positive dt_s",
                    units="ns",
                    samples_evaluated=len(frames),
                    reason="; ".join(ts_errors[:3]),
                    owner_approval_pending=False,
                )
            )

    pending_gates: List[str] = []
    if should_run_telemetry:
        frame_list = list(frames) if isinstance(frames, list) else []
        ins_gate = _eval_insertion_depth_gate(frame_list, spec)
        pk_gate, sus_gate, imp_gate = _eval_contact_force_gates(frame_list, spec, report)
        alt_gate = _eval_stage_aware_altitude_gate(frame_list, spec)
        for g in (ins_gate, pk_gate, sus_gate, imp_gate, alt_gate):
            gates.append(g)
            checks[g["gate_name"]] = g["status"] if g["reason"] is None else f"{g['status']}: {g['reason']}"
            if g["status"] == "FAIL":
                failures.append(f"{g['gate_name']}: {g['reason']}")
            elif g["status"].startswith("BLOCKED_"):
                blocked_reasons.append(f"{g['gate_name']}: {g['reason']}")
            elif g["status"] == "REQUIRES_OWNER_APPROVAL":
                pending_gates.append(g["gate_name"])
    else:
        for pending_key in pending:
            checks[pending_key] = "REQUIRES_OWNER_APPROVAL"

    all_pending = list(dict.fromkeys(list(pending) + pending_gates))
    all_gates_pass = all(g["status"] == "PASS" for g in gates)

    if failures:
        verdict = "FAIL"
        hard_ok = False
    elif blocked_reasons:
        verdict = "BLOCKED_MISSING_TELEMETRY"
        hard_ok = False
    elif all_pending or not all_gates_pass:
        verdict = "PENDING_OWNER_THRESHOLDS"
        hard_ok = True
    else:
        verdict = "QUALIFIED"
        hard_ok = True

    provenance_ok = checks.get("controller_provenance") == "PASS"
    steps_complete = checks.get("episode_steps_complete") == "PASS"
    integrity_errors = list(ts_errors)
    if not provenance_ok:
        integrity_errors.append(checks.get("controller_provenance", "provenance_failed"))
    if not steps_complete:
        integrity_errors.append(checks.get("episode_steps_complete", "incomplete_episode"))
    if is_diagnostic_only:
        integrity_errors.append("diagnostic-only artifact")

    data_integrity = {
        "status": "PASS" if (provenance_ok and steps_complete and timestamps_valid is not False and not is_diagnostic_only) else "FAIL",
        "provenance_valid": provenance_ok,
        "telemetry_complete": steps_complete,
        "shutdown_lifecycle_complete": shutdown_lifecycle_complete,
        "shutdown_mode": shutdown_mode,
        "timestamps_valid": timestamps_valid,
        "diagnostic_only": is_diagnostic_only,
        "errors": integrity_errors,
    }
    safety_gate_assessment = {
        "status": (
            "FAIL"
            if failures
            else (
                "BLOCKED_MISSING_TELEMETRY"
                if blocked_reasons
                else ("PENDING_OWNER_THRESHOLDS" if (all_pending or not all_gates_pass) else "PASS")
            )
        ),
        "gates": gates,
    }
    # Never invent insertion-success criteria; keep task outcome explicitly separate.
    raw_task_success = report.get("task_success")
    if not steps_complete:
        task_outcome = {"status": "INCOMPLETE", "reason": "episode did not complete required control/substep/obs counts"}
    elif isinstance(raw_task_success, bool):
        task_outcome = {
            "status": "INSERTION_SUCCESS" if raw_task_success else "INSERTION_FAILURE",
            "reason": "explicitly reported by upstream task evaluator",
        }
    else:
        task_outcome = {
            "status": "NOT_YET_EVALUATED",
            "reason": "owner-approved task success criteria not yet applied",
        }

    return {
        "verdict": verdict,
        "hard_gates_passed": hard_ok,
        "failures": failures,
        "blocked_reasons": blocked_reasons,
        "checks": checks,
        "gates": gates,
        "owner_approval_pending": all_pending,
        "data_integrity": data_integrity,
        "safety_gate_assessment": safety_gate_assessment,
        "task_outcome": task_outcome,
    }
