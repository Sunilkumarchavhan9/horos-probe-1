"""Two-stage simulation execution contract for HOROS PROBE-1 (Research-003).

Pass 1 runs headless physics-only rollouts with cameras disabled.
Pass 2 replays only accepted physics trajectories with RGB-D cameras enabled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class PhysicsOnlyPassConfig:
    """Configuration for Pass 1 (physics-only, zero camera rendering)."""

    control_hz: int = 100
    observation_hz: int = 20
    physics_dt: float = 0.002
    cameras_enabled: bool = False
    headless: bool = True
    record_joint_states: bool = True
    record_wrench: bool = True
    record_tactile: bool = True

    def __post_init__(self) -> None:
        if self.cameras_enabled:
            raise ValueError("Pass 1 (PhysicsOnlyPassConfig) requires cameras_enabled=False.")
        if self.control_hz <= 0 or self.observation_hz <= 0:
            raise ValueError("control_hz and observation_hz must be positive.")
        if self.control_hz % self.observation_hz != 0:
            raise ValueError("control_hz must be an integer multiple of observation_hz.")
        if self.physics_dt <= 0.0:
            raise ValueError("physics_dt must be positive.")


@dataclass(frozen=True)
class RGBDRenderReplayConfig:
    """Configuration for Pass 2 (RGB-D rendering replay on accepted trajectories)."""

    cameras_enabled: bool = True
    render_width: int = 320
    render_height: int = 180
    require_accepted_physics_trajectory: bool = True
    camera_names: Tuple[str, ...] = ("wrist_rgbd", "workspace_rgbd")

    def __post_init__(self) -> None:
        if not self.cameras_enabled:
            raise ValueError("Pass 2 (RGBDRenderReplayConfig) requires cameras_enabled=True.")
        if not self.require_accepted_physics_trajectory:
            raise ValueError("Pass 2 must require an accepted physics trajectory.")
        if self.render_width <= 0 or self.render_height <= 0:
            raise ValueError("render_width and render_height must be positive.")
        if not self.camera_names:
            raise ValueError("camera_names must not be empty.")


@dataclass(frozen=True)
class PhysicsTrajectoryRecord:
    """Summary of a Pass 1 physics rollout eligible for Pass 2 RGB-D rendering."""

    episode_id: str
    physics_passed: bool
    num_steps: int
    trajectory_sha256: str
    rejection_reason: Optional[str] = None


def validate_pass2_eligibility(
    pass2_cfg: RGBDRenderReplayConfig,
    trajectory: PhysicsTrajectoryRecord,
) -> None:
    """Fail closed if a trajectory is not eligible for Pass 2 RGB-D rendering."""
    if not trajectory.episode_id.strip():
        raise ValueError("trajectory.episode_id must be non-empty.")
    if pass2_cfg.require_accepted_physics_trajectory and not trajectory.physics_passed:
        reason = trajectory.rejection_reason or "physics_passed=False"
        raise ValueError(
            f"Episode {trajectory.episode_id!r} rejected for Pass 2 RGB-D rendering: {reason}."
        )
    if trajectory.num_steps <= 0:
        raise ValueError(
            f"Episode {trajectory.episode_id!r} has num_steps={trajectory.num_steps}; expected > 0."
        )
    if len(trajectory.trajectory_sha256.strip()) != 64:
        raise ValueError(
            f"Episode {trajectory.episode_id!r} has invalid trajectory_sha256."
        )


def build_two_stage_execution_plan(
    pass1_cfg: PhysicsOnlyPassConfig,
    pass2_cfg: RGBDRenderReplayConfig,
    trajectory: PhysicsTrajectoryRecord,
) -> Dict[str, Any]:
    """Validate and serialize the two-stage execution plan for an episode."""
    validate_pass2_eligibility(pass2_cfg, trajectory)
    return {
        "architecture": "two_stage_physics_first_render_second",
        "pass1_physics_only": asdict(pass1_cfg),
        "pass2_rgbd_replay": asdict(pass2_cfg),
        "trajectory": asdict(trajectory),
    }
