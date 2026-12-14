"""Two-stage simulation execution contract for HOROS PROBE-1 (Research-003).

Pass 1 runs headless physics-only rollouts with cameras disabled.
Pass 2 replays only accepted physics trajectories with RGB-D cameras enabled.

NOTE: This module currently provides static configuration validation, trajectory
eligibility checks, and execution-plan serialization (`STATIC_PLAN_ONLY`). Live
Isaac Sim Pass 1 / Pass 2 execution entry points fail closed until Modal/Isaac Sim
runtime qualification is completed.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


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

    @property
    def decimation_ratio(self) -> int:
        return self.control_hz // self.observation_hz


@dataclass(frozen=True)
class RGBDRenderReplayConfig:
    """Configuration for Pass 2 (RGB-D rendering replay on accepted trajectories)."""

    cameras_enabled: bool = True
    render_width: int = 320
    render_height: int = 180
    require_accepted_physics_trajectory: bool = True
    require_state_restoration_check: bool = True
    camera_names: Tuple[str, ...] = ("wrist_rgbd", "workspace_rgbd")

    def __post_init__(self) -> None:
        if not self.cameras_enabled:
            raise ValueError("Pass 2 (RGBDRenderReplayConfig) requires cameras_enabled=True.")
        if not self.require_accepted_physics_trajectory:
            raise ValueError("Pass 2 must require an accepted physics trajectory.")
        if not self.require_state_restoration_check:
            raise ValueError("Pass 2 must require initial state restoration verification.")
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
    seed: int = 0
    initial_state_sha256: Optional[str] = None
    control_hz: int = 100
    observation_hz: int = 20
    rejection_reason: Optional[str] = None


def _is_valid_sha256_hex(value: Optional[str]) -> bool:
    return bool(value and _HEX64_RE.match(value.strip()))


def validate_pass2_eligibility(
    pass2_cfg: RGBDRenderReplayConfig,
    trajectory: PhysicsTrajectoryRecord,
    pass1_cfg: Optional[PhysicsOnlyPassConfig] = None,
) -> None:
    """Fail closed if a trajectory is not eligible for Pass 2 RGB-D rendering."""
    if not trajectory.episode_id.strip():
        raise ValueError("trajectory.episode_id must be non-empty.")
    if trajectory.seed < 0:
        raise ValueError(f"Episode {trajectory.episode_id!r} has negative seed={trajectory.seed}.")
    if pass2_cfg.require_accepted_physics_trajectory and not trajectory.physics_passed:
        reason = trajectory.rejection_reason or "physics_passed=False"
        raise ValueError(
            f"Episode {trajectory.episode_id!r} rejected for Pass 2 RGB-D rendering: {reason}."
        )
    if trajectory.num_steps <= 0:
        raise ValueError(
            f"Episode {trajectory.episode_id!r} has num_steps={trajectory.num_steps}; expected > 0."
        )
    if not _is_valid_sha256_hex(trajectory.trajectory_sha256):
        raise ValueError(
            f"Episode {trajectory.episode_id!r} has invalid trajectory_sha256 (expected 64-char hex)."
        )
    if pass2_cfg.require_state_restoration_check and not _is_valid_sha256_hex(
        trajectory.initial_state_sha256
    ):
        raise ValueError(
            f"Episode {trajectory.episode_id!r} missing valid initial_state_sha256 for state restoration."
        )
    if pass1_cfg is not None:
        if trajectory.control_hz != pass1_cfg.control_hz:
            raise ValueError(
                f"Episode {trajectory.episode_id!r} control_hz={trajectory.control_hz} "
                f"does not match Pass 1 control_hz={pass1_cfg.control_hz}."
            )
        if trajectory.observation_hz != pass1_cfg.observation_hz:
            raise ValueError(
                f"Episode {trajectory.episode_id!r} observation_hz={trajectory.observation_hz} "
                f"does not match Pass 1 observation_hz={pass1_cfg.observation_hz}."
            )
        if trajectory.num_steps % pass1_cfg.decimation_ratio != 0:
            raise ValueError(
                f"Episode {trajectory.episode_id!r} num_steps={trajectory.num_steps} is not aligned "
                f"with camera replay decimation ratio {pass1_cfg.decimation_ratio}."
            )


def build_two_stage_execution_plan(
    pass1_cfg: PhysicsOnlyPassConfig,
    pass2_cfg: RGBDRenderReplayConfig,
    trajectory: PhysicsTrajectoryRecord,
) -> Dict[str, Any]:
    """Validate and serialize the static two-stage execution plan (no simulator execution)."""
    validate_pass2_eligibility(pass2_cfg, trajectory, pass1_cfg=pass1_cfg)
    expected_camera_frames = trajectory.num_steps // pass1_cfg.decimation_ratio
    return {
        "architecture": "two_stage_physics_first_render_second",
        "execution_mode": "STATIC_PLAN_ONLY",
        "live_simulator_executed": False,
        "pass1_physics_only": asdict(pass1_cfg),
        "pass2_rgbd_replay": asdict(pass2_cfg),
        "trajectory": asdict(trajectory),
        "alignment_contract": {
            "decimation_ratio": pass1_cfg.decimation_ratio,
            "expected_camera_frames": expected_camera_frames,
            "seed_preserved": trajectory.seed,
            "initial_state_sha256": trajectory.initial_state_sha256,
        },
    }


def execute_pass1_physics_only(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Live Pass 1 physics rollout entry point (unimplemented until Modal/Isaac Sim qualification)."""
    raise NotImplementedError(
        "Live Pass 1 physics execution is NOT_IMPLEMENTED; complete Phase 0.3B live Isaac Sim qualification first."
    )


def execute_pass2_rgbd_replay(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Live Pass 2 RGB-D replay entry point (unimplemented until Modal/Isaac Sim qualification)."""
    raise NotImplementedError(
        "Live Pass 2 RGB-D replay is NOT_IMPLEMENTED; complete Phase 0.3B live Isaac Sim qualification first."
    )
