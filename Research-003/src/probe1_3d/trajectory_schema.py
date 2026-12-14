"""Phase 0.3D trajectory data schema for HOROS PROBE-1 3D peg-in-hole simulation.

Defines validated, unit-explicit, frame-explicit dataclasses for future trajectory
collection without generating synthetic datasets.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

TRAJECTORY_SCHEMA_VERSION = "probe1_3d_trajectory_v0.2"

ALLOWED_TASK_PHASES = (
    "approach",
    "alignment",
    "contact",
    "insertion",
    "recovery",
    "terminal",
)

ALLOWED_TERMINATION_REASONS = (
    "success",
    "timeout",
    "penetration_limit",
    "force_limit",
    "workspace_bounds",
    "joint_limit",
    "simulator_error",
)


def _assert_finite_array(name: str, arr: np.ndarray, expected_shape: Tuple[int, ...]) -> None:
    arr_np = np.asarray(arr)
    if arr_np.shape != expected_shape:
        raise ValueError(f"{name} expected shape {expected_shape}, got {arr_np.shape}.")
    if not np.issubdtype(arr_np.dtype, np.number) or not bool(np.isfinite(arr_np).all()):
        raise ValueError(f"{name} must contain finite numeric values.")


@dataclass(frozen=True)
class RobotStateRecord:
    """Observable robot state at a 20 Hz observation step (world/flange frames)."""

    joint_positions: np.ndarray    # (7,) rad, Franka panda_joint1..7
    joint_velocities: np.ndarray   # (7,) rad/s, Franka panda_joint1..7
    end_effector_pose: np.ndarray  # (4, 4) SE(3) in env world frame (m, unitless R)

    def __post_init__(self) -> None:
        _assert_finite_array("joint_positions", self.joint_positions, (7,))
        _assert_finite_array("joint_velocities", self.joint_velocities, (7,))
        _assert_finite_array("end_effector_pose", self.end_effector_pose, (4, 4))


@dataclass(frozen=True)
class ContactObservationRecord:
    """Contact observation record with explicit implementation status for missing sensors."""

    peg_net_force_w: np.ndarray                  # (3,) N in world frame
    peg_wall_force_matrix_w: Optional[np.ndarray] = None  # (4, 3) N per hole wall
    wrench_6d: Optional[np.ndarray] = None       # (6,) [N, N, N, N*m, N*m, N*m] (NOT_IMPLEMENTED)
    tactile_sensor: Optional[np.ndarray] = None  # (64, 3) N (NOT_IMPLEMENTED)
    wrench_6d_status: str = "NOT_IMPLEMENTED"
    tactile_sensor_status: str = "NOT_IMPLEMENTED"

    def __post_init__(self) -> None:
        _assert_finite_array("peg_net_force_w", self.peg_net_force_w, (3,))
        if self.peg_wall_force_matrix_w is not None:
            _assert_finite_array("peg_wall_force_matrix_w", self.peg_wall_force_matrix_w, (4, 3))
        if self.wrench_6d is not None:
            _assert_finite_array("wrench_6d", self.wrench_6d, (6,))
        if self.tactile_sensor is not None:
            _assert_finite_array("tactile_sensor", self.tactile_sensor, (64, 3))


@dataclass(frozen=True)
class RGBDObservationSpec:
    """Validated RGB-D observation metadata and array shape contract."""

    wrist_rgb_shape: Tuple[int, int, int] = (180, 320, 3)
    wrist_depth_shape: Tuple[int, int] = (180, 320)
    workspace_rgb_shape: Tuple[int, int, int] = (180, 320, 3)
    workspace_depth_shape: Tuple[int, int] = (180, 320)
    depth_unit: str = "m"
    camera_convention: str = "ros"


@dataclass(frozen=True)
class TrajectoryStepRecord:
    """Single 20 Hz observation step within a PROBE-1 3D peg-in-hole trajectory."""

    timestamp: float                   # s, simulation time since episode reset
    robot_state: RobotStateRecord
    action: np.ndarray                 # (5, 6) [dx, dy, dz (m), drx, dry, drz (rad)] at 100 Hz
    peg_pose: np.ndarray               # (4, 4) SE(3) in env world frame (privileged)
    hole_pose: np.ndarray              # (4, 4) SE(3) in env world frame (privileged)
    contact_observations: ContactObservationRecord
    rgb_observation: Dict[str, Tuple[int, int, int]]
    depth_observation: Dict[str, Tuple[int, int]]
    task_phase: str
    recovery_action: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp) or self.timestamp < 0.0:
            raise ValueError(f"timestamp must be finite and >= 0, got {self.timestamp!r}.")
        _assert_finite_array("action", self.action, (5, 6))
        _assert_finite_array("peg_pose", self.peg_pose, (4, 4))
        _assert_finite_array("hole_pose", self.hole_pose, (4, 4))
        if self.task_phase not in ALLOWED_TASK_PHASES:
            raise ValueError(f"Unsupported task_phase {self.task_phase!r}.")
        if set(self.rgb_observation.keys()) != {"wrist_rgbd", "workspace_rgbd"}:
            raise ValueError("rgb_observation must contain 'wrist_rgbd' and 'workspace_rgbd'.")
        if set(self.depth_observation.keys()) != {"wrist_rgbd", "workspace_rgbd"}:
            raise ValueError("depth_observation must contain 'wrist_rgbd' and 'workspace_rgbd'.")


@dataclass(frozen=True)
class TrajectoryRecord:
    """Complete episode-level trajectory schema for PROBE-1 3D peg-in-hole."""

    trajectory_id: str
    environment_id: str
    simulation_version: str
    random_seed: int
    steps: Tuple[TrajectoryStepRecord, ...]
    success_label: bool
    failure_label: Optional[str]
    termination_reason: str
    schema_version: str = TRAJECTORY_SCHEMA_VERSION
    rgbd_spec: RGBDObservationSpec = field(default_factory=RGBDObservationSpec)

    def __post_init__(self) -> None:
        if not self.trajectory_id.strip():
            raise ValueError("trajectory_id must be non-empty.")
        if not self.environment_id.strip():
            raise ValueError("environment_id must be non-empty.")
        if not self.simulation_version.strip():
            raise ValueError("simulation_version must be non-empty.")
        if self.random_seed < 0:
            raise ValueError("random_seed must be >= 0.")
        if not self.steps:
            raise ValueError("TrajectoryRecord must contain at least one step.")
        if self.termination_reason not in ALLOWED_TERMINATION_REASONS:
            raise ValueError(f"Unsupported termination_reason {self.termination_reason!r}.")
        if self.success_label and self.failure_label is not None:
            raise ValueError("Successful trajectory cannot also carry a non-null failure_label.")
        if not self.success_label and (not self.failure_label or not self.failure_label.strip()):
            raise ValueError("Failed trajectory must specify a non-empty failure_label.")
        for idx in range(1, len(self.steps)):
            if self.steps[idx].timestamp <= self.steps[idx - 1].timestamp:
                raise ValueError("Step timestamps must be strictly increasing.")

    def to_metadata_summary(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "trajectory_id": self.trajectory_id,
            "environment_id": self.environment_id,
            "simulation_version": self.simulation_version,
            "random_seed": self.random_seed,
            "num_steps": len(self.steps),
            "success_label": self.success_label,
            "failure_label": self.failure_label,
            "termination_reason": self.termination_reason,
            "rgbd_spec": asdict(self.rgbd_spec),
        }
