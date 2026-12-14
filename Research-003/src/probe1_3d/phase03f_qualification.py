"""Phase 0.3F Live Runtime, Franka Control, Peg Grasp Prep, and Sensor Qualification.

Builds on `modal_sim_infra`, `isaac_live_scene`, and `runtime_qualification` without
duplicating or weakening existing approval gates. Never fabricates sensor readings
or converts NOT_VERIFIED into PASS.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from probe1_3d.modal_sim_infra import HumanApprovalGate, redact_secrets

PHASE03F_STATUSES = (
    "PASS",
    "FAIL",
    "NOT_VERIFIED",
    "NOT_IMPLEMENTED",
    "BLOCKED_BY_APPROVAL",
)

EXPECTED_PANDA_ARM_JOINTS: Tuple[str, ...] = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)
EXPECTED_PANDA_FINGER_JOINTS: Tuple[str, ...] = (
    "panda_finger_joint1",
    "panda_finger_joint2",
)


@dataclass(frozen=True)
class PegGraspPrepSpec:
    """Physically justified Franka Hand -> Peg grasp preparation specification.

    Explicitly distinguishes kinematic initialization (e.g. spawning peg between
    open fingers before closing) from a verified physical friction grasp.
    """

    gripper_prim_path: str = "{ENV_REGEX_NS}/Robot/panda_hand"
    left_finger_link: str = "panda_leftfinger"
    right_finger_link: str = "panda_rightfinger"
    finger_open_width_m: float = 0.040
    finger_closed_width_m: float = 0.019  # Slightly below 0.020 m peg diameter for grip force
    peg_diameter_m: float = 0.020
    peg_length_m: float = 0.060
    grasp_offset_from_hand_z_m: float = 0.1034  # Panda hand-to-finger-pad offset
    grasp_mode: str = "PHYSICAL_FRICTION_CLOSURE"
    kinematic_init_is_physical_grasp: bool = False

    def __post_init__(self) -> None:
        if self.finger_open_width_m <= self.peg_diameter_m:
            raise ValueError("finger_open_width_m must exceed peg_diameter_m before closing.")
        if self.finger_closed_width_m <= 0.0 or self.finger_closed_width_m >= self.peg_diameter_m:
            raise ValueError("finger_closed_width_m must be in (0, peg_diameter_m) to apply grip.")
        if self.kinematic_init_is_physical_grasp:
            raise ValueError("Kinematic initialization must NEVER be claimed as a physical grasp.")
        if self.grasp_mode not in ("PHYSICAL_FRICTION_CLOSURE", "KINEMATIC_INIT_ONLY"):
            raise ValueError(f"Unsupported grasp_mode: {self.grasp_mode!r}")


@dataclass(frozen=True)
class Phase03FCheckResult:
    """Structured Phase 0.3F check record with required evidence & metadata fields."""

    check_name: str
    status: str
    expected_behavior: str
    actual_observation: str
    evidence_location: str
    runtime_metadata: Dict[str, Any] = field(default_factory=dict)
    failure_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.status not in PHASE03F_STATUSES:
            raise ValueError(f"Invalid Phase 0.3F status {self.status!r}; expected {PHASE03F_STATUSES}.")
        if not self.check_name.strip():
            raise ValueError("check_name must be non-empty.")


@dataclass(frozen=True)
class Phase03FQualificationReport:
    """Complete Phase 0.3F qualification report."""

    overall_status: str
    checks: Tuple[Phase03FCheckResult, ...]
    approval_status: Dict[str, Any]
    generated_at_utc: str
    task_trajectories_recorded: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return redact_secrets(
            {
                "overall_status": self.overall_status,
                "task_trajectories_recorded": self.task_trajectories_recorded,
                "generated_at_utc": self.generated_at_utc,
                "approval_status": self.approval_status,
                "checks": [asdict(c) for c in self.checks],
            }
        )


def validate_franka_joint_motion(
    *,
    joint_names: Tuple[str, ...],
    q_initial: np.ndarray,
    q_commanded: np.ndarray,
    q_measured: np.ndarray,
    dq_measured: np.ndarray,
    min_motion_rad: float = 1e-4,
) -> Phase03FCheckResult:
    """Verify Franka joint ordering, finiteness, and actual observed joint movement."""
    if tuple(joint_names[:7]) != EXPECTED_PANDA_ARM_JOINTS:
        return Phase03FCheckResult(
            check_name="franka_articulation_control",
            status="FAIL",
            expected_behavior="Franka 7-DoF arm joints ordered panda_joint1..7 with observed motion.",
            actual_observation=f"Observed joint ordering {joint_names[:7]!r}.",
            evidence_location="live_scene:robot",
            failure_reason="Franka arm joint ordering mismatch.",
        )

    for arr_name, arr in (
        ("q_initial", q_initial),
        ("q_commanded", q_commanded),
        ("q_measured", q_measured),
        ("dq_measured", dq_measured),
    ):
        a = np.asarray(arr)
        if not bool(np.isfinite(a).all()):
            return Phase03FCheckResult(
                check_name="franka_articulation_control",
                status="FAIL",
                expected_behavior="Finite joint positions and velocities.",
                actual_observation=f"Non-finite values in {arr_name}.",
                evidence_location="live_scene:robot",
                failure_reason=f"Non-finite {arr_name}.",
            )

    delta_q = float(np.max(np.abs(np.asarray(q_measured)[:7] - np.asarray(q_initial)[:7])))
    if delta_q < min_motion_rad:
        return Phase03FCheckResult(
            check_name="franka_articulation_control",
            status="FAIL",
            expected_behavior=f"Observed arm joint delta >= {min_motion_rad} rad.",
            actual_observation=f"Max arm joint delta was {delta_q:.6f} rad.",
            evidence_location="live_scene:robot",
            runtime_metadata={"max_delta_q_rad": delta_q},
            failure_reason="Commanded motion did not produce observed joint movement.",
        )

    return Phase03FCheckResult(
        check_name="franka_articulation_control",
        status="PASS",
        expected_behavior=f"Observed arm joint delta >= {min_motion_rad} rad.",
        actual_observation=f"Franka moved by max {delta_q:.6f} rad with finite velocities.",
        evidence_location="live_scene:robot",
        runtime_metadata={
            "joint_names": list(joint_names),
            "q_initial": np.asarray(q_initial).tolist(),
            "q_commanded": np.asarray(q_commanded).tolist(),
            "q_measured": np.asarray(q_measured).tolist(),
            "max_delta_q_rad": delta_q,
        },
    )


def evaluate_phase03f_report(
    checks: Tuple[Phase03FCheckResult, ...],
    *,
    gate: HumanApprovalGate,
) -> Phase03FQualificationReport:
    """Aggregate Phase 0.3F checks without ever converting NOT_VERIFIED to PASS."""
    statuses = [c.status for c in checks]
    if any(s == "BLOCKED_BY_APPROVAL" for s in statuses):
        overall = "BLOCKED_BY_APPROVAL"
    elif any(s == "FAIL" for s in statuses):
        overall = "FAIL"
    elif any(s in ("NOT_VERIFIED", "NOT_IMPLEMENTED") for s in statuses):
        overall = "NOT_VERIFIED"
    elif checks and all(s == "PASS" for s in statuses):
        overall = "PASS"
    else:
        overall = "NOT_VERIFIED"

    return Phase03FQualificationReport(
        overall_status=overall,
        checks=checks,
        approval_status={
            "nvidia_eula_accepted": gate.nvidia_eula_accepted,
            "approve_remote_image_build": gate.approve_remote_image_build,
            "approve_gpu_provisioning": gate.approve_gpu_provisioning,
            "approve_paid_job_execution": gate.approve_paid_job_execution,
            "approve_remote_artifact_write": gate.approve_remote_artifact_write,
            "approver_identity_present": bool(gate.approver_identity and gate.approver_identity.strip()),
        },
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        task_trajectories_recorded=0,
    )
