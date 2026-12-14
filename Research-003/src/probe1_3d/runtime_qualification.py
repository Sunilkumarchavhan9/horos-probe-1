"""Phase 0.3E structured runtime qualification and acceptance evaluator for HOROS PROBE-1.

Separates qualification into 6 explicit stages:
1. static_configuration_validation
2. runtime_initialization_validation
3. robot_articulation_validation
4. physics_stepping_validation
5. camera_rendering_validation
6. contact_sensor_validation

Each stage reports PASS, FAIL, or NOT_VERIFIED. Overall qualification passes ONLY
when all 6 stages report PASS from actual simulator execution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from probe1_3d.modal_sim_infra import redact_secrets

STAGE_ORDER: Tuple[str, ...] = (
    "static_configuration_validation",
    "runtime_initialization_validation",
    "robot_articulation_validation",
    "physics_stepping_validation",
    "camera_rendering_validation",
    "contact_sensor_validation",
)

ALLOWED_STAGE_STATUSES = ("PASS", "FAIL", "NOT_VERIFIED")


@dataclass(frozen=True)
class StageResult:
    """Structured result for one Phase 0.3E qualification stage."""

    stage: str
    status: str
    reason: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.stage not in STAGE_ORDER:
            raise ValueError(f"Unknown qualification stage: {self.stage!r}")
        if self.status not in ALLOWED_STAGE_STATUSES:
            raise ValueError(f"Invalid stage status {self.status!r}; expected {ALLOWED_STAGE_STATUSES}.")


@dataclass(frozen=True)
class QualificationReport:
    """Complete structured Phase 0.3E qualification report."""

    overall_status: str
    acceptance_criteria_met: bool
    stages: Dict[str, StageResult]
    blocking_reasons: Tuple[str, ...]
    generated_at_utc: str
    task_trajectories_recorded: int = 0
    runtime_attestation: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return redact_secrets(
            {
                "overall_status": self.overall_status,
                "acceptance_criteria_met": self.acceptance_criteria_met,
                "task_trajectories_recorded": self.task_trajectories_recorded,
                "blocking_reasons": list(self.blocking_reasons),
                "generated_at_utc": self.generated_at_utc,
                "stages": {k: asdict(v) for k, v in self.stages.items()},
                "runtime_attestation": self.runtime_attestation,
            }
        )


def evaluate_qualification_acceptance(
    stage_results: Dict[str, StageResult],
    *,
    runtime_attestation: Optional[Dict[str, Any]] = None,
) -> QualificationReport:
    """Compute overall qualification status; fail closed unless all 6 stages PASS."""
    normalized: Dict[str, StageResult] = {}
    blocking: List[str] = []

    for stage_name in STAGE_ORDER:
        res = stage_results.get(stage_name)
        if res is None:
            res = StageResult(
                stage=stage_name,
                status="NOT_VERIFIED",
                reason="Stage was not executed.",
            )
        normalized[stage_name] = res
        if res.status == "FAIL":
            blocking.append(f"{stage_name} FAILED: {res.reason or 'unspecified failure'}")
        elif res.status == "NOT_VERIFIED":
            blocking.append(f"{stage_name} NOT_VERIFIED: {res.reason or 'requires live runtime'}")

    statuses = [normalized[s].status for s in STAGE_ORDER]
    if all(st == "PASS" for st in statuses):
        overall = "QUALIFICATION_PASSED"
        accepted = True
    elif any(st == "FAIL" for st in statuses):
        overall = "QUALIFICATION_FAILED"
        accepted = False
    else:
        overall = "NOT_VERIFIED"
        accepted = False

    return QualificationReport(
        overall_status=overall,
        acceptance_criteria_met=accepted,
        stages=normalized,
        blocking_reasons=tuple(blocking),
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        task_trajectories_recorded=0,
        runtime_attestation=runtime_attestation or {},
    )


def evaluate_contact_interaction_evidence(
    *,
    net_forces_w: Optional[np.ndarray],
    force_matrix_w: Optional[np.ndarray] = None,
    min_contact_force_n: float = 1e-3,
) -> StageResult:
    """Validate that contact sensor readings come from actual non-zero simulation interaction."""
    if net_forces_w is None:
        return StageResult(
            stage="contact_sensor_validation",
            status="NOT_VERIFIED",
            reason="ContactSensor net_forces_w was not captured in a live simulation.",
        )

    nf = np.asarray(net_forces_w)
    if nf.ndim < 2 or nf.shape[-1] != 3 or not bool(np.isfinite(nf).all()):
        return StageResult(
            stage="contact_sensor_validation",
            status="FAIL",
            reason=f"Invalid net_forces_w shape/finiteness: shape={nf.shape}.",
        )

    max_force_n = float(np.linalg.norm(nf, axis=-1).max()) if nf.size else 0.0
    details: Dict[str, Any] = {
        "net_forces_shape": list(nf.shape),
        "max_net_force_n": max_force_n,
    }

    if force_matrix_w is not None:
        fm = np.asarray(force_matrix_w)
        if fm.ndim < 3 or fm.shape[-1] != 3 or not bool(np.isfinite(fm).all()):
            return StageResult(
                stage="contact_sensor_validation",
                status="FAIL",
                reason=f"Invalid force_matrix_w shape/finiteness: shape={fm.shape}.",
                details=details,
            )
        details["force_matrix_shape"] = list(fm.shape)
        details["max_wall_force_n"] = float(np.linalg.norm(fm, axis=-1).max()) if fm.size else 0.0

    if max_force_n < min_contact_force_n:
        return StageResult(
            stage="contact_sensor_validation",
            status="FAIL",
            reason=(
                f"No physical contact interaction observed (max_net_force_n={max_force_n:.6f} N "
                f"< {min_contact_force_n} N)."
            ),
            details=details,
        )

    return StageResult(
        stage="contact_sensor_validation",
        status="PASS",
        details=details,
    )
