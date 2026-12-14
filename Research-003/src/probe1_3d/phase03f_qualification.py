"""Phase 0.3F Live Runtime, Franka Control, Peg Grasp Prep, and Sensor Qualification.

Builds on `modal_sim_infra`, `isaac_live_scene`, and `runtime_qualification` without
duplicating or weakening existing approval gates. Never fabricates sensor readings
or converts NOT_VERIFIED into PASS.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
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


def probe_vulkan_and_rtx_runtime(
    *,
    expected_gpu_name: Optional[str] = None,
    rtx_rendering_verified: Optional[bool] = None,
    vulkaninfo_stdout: Optional[str] = None,
    vulkaninfo_returncode: Optional[int] = None,
    evidence_location: str = "runtime:vulkan_rtx",
) -> Phase03FCheckResult:
    """Verify actual Vulkan device initialization, NVIDIA driver, GPU identity, and RTX rendering.

    Never treats /usr/share/vulkan/icd.d directory existence or CUDA availability as proof.
    """
    stdout_text = vulkaninfo_stdout
    rc = vulkaninfo_returncode
    vulkaninfo_bin = shutil.which("vulkaninfo")

    if stdout_text is None or rc is None:
        if not vulkaninfo_bin:
            return Phase03FCheckResult(
                check_name="vulkan_and_rtx_runtime",
                status="NOT_VERIFIED",
                expected_behavior="Vulkan instance/device initialized with NVIDIA driver and headless RTX rendering.",
                actual_observation="vulkaninfo binary not found; Vulkan runtime unverified.",
                evidence_location=evidence_location,
                runtime_metadata={
                    "vulkaninfo_available": False,
                    "vulkan_initialized": False,
                    "nvidia_vulkan_driver_present": False,
                    "rtx_rendering_verified": bool(rtx_rendering_verified) if rtx_rendering_verified is not None else False,
                },
                failure_reason="vulkaninfo not installed on host.",
            )
        try:
            proc = subprocess.run(
                [vulkaninfo_bin, "--summary"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            stdout_text = proc.stdout or ""
            rc = proc.returncode
        except Exception as exc:
            return Phase03FCheckResult(
                check_name="vulkan_and_rtx_runtime",
                status="FAIL",
                expected_behavior="vulkaninfo --summary succeeds and enumerates NVIDIA GPU.",
                actual_observation=f"vulkaninfo execution error: {exc}",
                evidence_location=evidence_location,
                failure_reason=str(exc),
            )

    devices = re.findall(r"deviceName\s*=\s*(.+)", stdout_text)
    drivers = re.findall(r"driverName\s*=\s*(.+)", stdout_text)
    devices = [d.strip() for d in devices if d.strip()]
    drivers = [d.strip() for d in drivers if d.strip()]

    vulkan_initialized = (rc == 0) and len(devices) > 0
    nvidia_driver_present = any("nvidia" in d.lower() for d in devices + drivers)
    gpu_matches = (
        any(expected_gpu_name.lower() in d.lower() for d in devices)
        if expected_gpu_name
        else nvidia_driver_present
    )

    meta: Dict[str, Any] = {
        "vulkaninfo_returncode": rc,
        "vulkan_initialized": vulkan_initialized,
        "detected_vulkan_devices": devices,
        "detected_vulkan_drivers": drivers,
        "nvidia_vulkan_driver_present": nvidia_driver_present,
        "expected_gpu_name": expected_gpu_name,
        "selected_gpu_matches_expected": gpu_matches,
        "rtx_rendering_verified": rtx_rendering_verified,
    }

    if not vulkan_initialized:
        return Phase03FCheckResult(
            check_name="vulkan_and_rtx_runtime",
            status="FAIL",
            expected_behavior="Vulkan instance/device initialized with >= 1 physical device.",
            actual_observation=f"vulkaninfo rc={rc}, devices={devices}",
            evidence_location=evidence_location,
            runtime_metadata=meta,
            failure_reason="Vulkan device initialization failed.",
        )
    if not nvidia_driver_present or not gpu_matches:
        return Phase03FCheckResult(
            check_name="vulkan_and_rtx_runtime",
            status="FAIL",
            expected_behavior=f"NVIDIA Vulkan driver and GPU ({expected_gpu_name or 'NVIDIA'}) active.",
            actual_observation=f"devices={devices}, drivers={drivers}",
            evidence_location=evidence_location,
            runtime_metadata=meta,
            failure_reason="Expected NVIDIA GPU / Vulkan driver not found.",
        )
    if rtx_rendering_verified is None:
        return Phase03FCheckResult(
            check_name="vulkan_and_rtx_runtime",
            status="NOT_VERIFIED",
            expected_behavior="Headless RTX rendering verified via live Isaac Sim camera frame.",
            actual_observation="Vulkan NVIDIA device enumerated, but headless RTX rendering not yet verified.",
            evidence_location=evidence_location,
            runtime_metadata=meta,
            failure_reason="rtx_rendering_verified is None.",
        )
    if not rtx_rendering_verified:
        return Phase03FCheckResult(
            check_name="vulkan_and_rtx_runtime",
            status="FAIL",
            expected_behavior="Headless RTX rendering produces valid RGB-D frames.",
            actual_observation="Headless RTX rendering failed despite Vulkan device availability.",
            evidence_location=evidence_location,
            runtime_metadata=meta,
            failure_reason="Headless RTX rendering failed.",
        )

    return Phase03FCheckResult(
        check_name="vulkan_and_rtx_runtime",
        status="PASS",
        expected_behavior="Vulkan NVIDIA device initialized and headless RTX rendering verified.",
        actual_observation=f"Vulkan devices={devices}, RTX rendering verified.",
        evidence_location=evidence_location,
        runtime_metadata=meta,
    )


def validate_physics_behavior(
    *,
    rigid_bodies_initialized: bool,
    pos_initial: np.ndarray,
    vel_initial: np.ndarray,
    pos_final: np.ndarray,
    vel_final: np.ndarray,
    table_top_z: float = 0.0,
    min_gravity_drop_m: float = 1e-3,
    max_penetration_m: float = 0.005,
    expect_collision_contact: bool = False,
    collision_contact_force_n: Optional[float] = None,
    evidence_location: str = "live_scene:physics",
) -> Phase03FCheckResult:
    """Validate measurable physics behavior: init, gravity drop, collision bounds, and finiteness."""
    p0 = np.asarray(pos_initial, dtype=np.float64)
    v0 = np.asarray(vel_initial, dtype=np.float64)
    p1 = np.asarray(pos_final, dtype=np.float64)
    v1 = np.asarray(vel_final, dtype=np.float64)

    for name, arr in (("pos_initial", p0), ("vel_initial", v0), ("pos_final", p1), ("vel_final", v1)):
        if arr.shape != (3,) or not bool(np.isfinite(arr).all()):
            return Phase03FCheckResult(
                check_name="physics_validation",
                status="FAIL",
                expected_behavior="Finite 3D rigid-body positions and velocities.",
                actual_observation=f"Invalid/non-finite {name}: {arr!r}",
                evidence_location=evidence_location,
                failure_reason=f"Non-finite or malformed {name}.",
            )

    drop_m = float(p0[2] - p1[2])
    meta: Dict[str, Any] = {
        "rigid_bodies_initialized": rigid_bodies_initialized,
        "pos_initial": p0.tolist(),
        "vel_initial": v0.tolist(),
        "pos_final": p1.tolist(),
        "vel_final": v1.tolist(),
        "gravity_drop_m": drop_m,
        "collision_contact_force_n": collision_contact_force_n,
    }

    if not rigid_bodies_initialized:
        return Phase03FCheckResult(
            check_name="physics_validation",
            status="FAIL",
            expected_behavior="All rigid bodies (table, peg, hole walls) initialized.",
            actual_observation="One or more rigid bodies not initialized.",
            evidence_location=evidence_location,
            runtime_metadata=meta,
            failure_reason="Rigid bodies not initialized.",
        )

    if drop_m < min_gravity_drop_m:
        return Phase03FCheckResult(
            check_name="physics_validation",
            status="FAIL",
            expected_behavior=f"Gravity produces downward displacement >= {min_gravity_drop_m} m.",
            actual_observation=f"Observed vertical drop was {drop_m:.6f} m.",
            evidence_location=evidence_location,
            runtime_metadata=meta,
            failure_reason="Insufficient gravity displacement observed.",
        )

    if float(p1[2]) < (table_top_z - max_penetration_m):
        return Phase03FCheckResult(
            check_name="physics_validation",
            status="FAIL",
            expected_behavior=f"Collision prevents tunneling below {table_top_z - max_penetration_m:.4f} m.",
            actual_observation=f"Peg tunneled to z={float(p1[2]):.6f} m.",
            evidence_location=evidence_location,
            runtime_metadata=meta,
            failure_reason="Rigid-body collision tunneling detected.",
        )

    if expect_collision_contact:
        if collision_contact_force_n is None or not math.isfinite(collision_contact_force_n) or collision_contact_force_n <= 0.0:
            return Phase03FCheckResult(
                check_name="physics_validation",
                status="FAIL",
                expected_behavior="Measurable positive contact force during collision.",
                actual_observation=f"Observed contact force={collision_contact_force_n!r} N.",
                evidence_location=evidence_location,
                runtime_metadata=meta,
                failure_reason="Expected collision contact force was not observed.",
            )

    return Phase03FCheckResult(
        check_name="physics_validation",
        status="PASS",
        expected_behavior="Rigid bodies initialized, gravity displacement & collision bounds verified.",
        actual_observation=f"Observed drop={drop_m:.4f} m, z_final={float(p1[2]):.4f} m.",
        evidence_location=evidence_location,
        runtime_metadata=meta,
    )
