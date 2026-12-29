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
    peg_radius_m: float = 0.010
    hole_radius_m: float = 0.01045
    max_radial_divergence_m: float = 0.10
    joint_limit_soft_margin_rad: float = 0.15
    # Thresholds without a canonical prior spec remain REQUIRES_OWNER_APPROVAL.
    min_required_insertion_depth_m: Optional[float] = None
    max_allowed_contact_force_n: Optional[float] = None
    max_allowed_altitude_error_m: Optional[float] = None
    # Proposed (unapproved) values derived in Phase 2.3AC.9 from geometry, controller params, and ep01/v2.1 data.
    proposed_min_required_insertion_depth_m: float = 0.0175
    proposed_max_allowed_contact_force_n: float = 25.0
    proposed_max_allowed_contact_force_impulse_n: float = 50.0
    proposed_max_allowed_altitude_error_m: float = 0.050
    max_allowed_recovery_cycles: int = 5
    training_permitted: int = 0
    diagnostic_telemetry_subdir: str = DIAGNOSTIC_TELEMETRY_SUBDIR

    def owner_approval_pending_thresholds(self) -> List[str]:
        pending: List[str] = []
        if self.min_required_insertion_depth_m is None:
            pending.append("min_required_insertion_depth_m")
        if self.max_allowed_contact_force_n is None:
            pending.append("max_allowed_contact_force_n")
        if self.max_allowed_altitude_error_m is None:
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
                "proposed_impulse_ceiling_n": self.proposed_max_allowed_contact_force_impulse_n,
                "unit": "N",
                "status": "REQUIRES_OWNER_APPROVAL",
                "derivation": "Existing controller excessive_force_threshold_n (25.0 N); 2.56x above ep01 p95 (9.77 N)",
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


def evaluate_full_episode_qualification(
    report: Dict[str, Any],
    spec: FullEpisodeQualificationSpec = PHASE23AC8_QUALIFICATION_SPEC,
) -> Dict[str, Any]:
    """Fail-closed qualification evaluator distinguishing hard gates from owner-pending gates."""
    checks: Dict[str, str] = {}
    failures: List[str] = []

    def _check(name: str, passed: bool, reason: str = "") -> None:
        checks[name] = "PASS" if passed else f"FAIL: {reason}"
        if not passed:
            failures.append(f"{name}: {reason}")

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
    _check(
        "shutdown_honestly_classified",
        report.get("shutdown_mode") in ("GRACEFUL", "FORCED_EXIT"),
        f"unrecognized shutdown_mode={report.get('shutdown_mode')!r}",
    )

    for pending_key in spec.owner_approval_pending_thresholds():
        checks[pending_key] = "REQUIRES_OWNER_APPROVAL"

    return {
        "verdict": "FAIL" if failures else "PENDING_OWNER_THRESHOLDS",
        "hard_gates_passed": len(failures) == 0,
        "failures": failures,
        "checks": checks,
        "owner_approval_pending": spec.owner_approval_pending_thresholds(),
    }
