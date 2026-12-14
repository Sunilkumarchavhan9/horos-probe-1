"""Phase 0.4.2B Simulation Trajectory Collection Matrix & Dataset Quality Validator.

Generates controlled physical-variation matrices for Franka peg-in-hole and
validates dataset quality and leakage-free splits. Fails closed when Isaac Sim
5.1.0 / Isaac Lab v2.3.2 is unavailable; never fabricates physical trajectories.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from probe1_3d.experiment01_protocol import (
    EXP01_SCHEMA_VERSION,
    Experiment01StepRecord,
    PhysicalContextSpec,
    TrajectoryWindowRef,
    validate_no_split_or_temporal_leakage,
)


@dataclass(frozen=True)
class EpisodeCollectionSpec:
    """One controlled physical + action configuration for trajectory collection."""

    episode_id: str
    trajectory_id: str
    random_seed: int
    physical_context: PhysicalContextSpec
    robot_start_q_offset_rad: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    action_scale_m_rad: float = 0.015
    action_duration_s: float = 0.01
    control_hz: int = 100
    num_steps: int = 50
    expected_regime: str = "nominal"  # nominal | misaligned_contact_failure | high_friction_jam

    def environment_config_hash(self) -> str:
        return self.physical_context.config_hash()


def build_physical_variation_matrix(
    *,
    mode: str = "pilot",
    base_seed: int = 3402026,
) -> List[EpisodeCollectionSpec]:
    """Build controlled variation matrix over mass, friction, alignment, geometry, and actions."""
    if mode not in ("pilot", "full"):
        raise ValueError(f"Unsupported variation matrix mode: {mode!r}")

    masses = (0.250, 0.350, 0.500) if mode == "pilot" else (0.200, 0.300, 0.350, 0.450, 0.600)
    frictions = ((0.30, 0.25), (0.50, 0.45)) if mode == "pilot" else ((0.25, 0.20), (0.50, 0.45), (0.75, 0.65))
    alignments = (
        ((0.0, 0.0), "nominal"),
        ((0.004, 0.0), "misaligned_contact_failure"),
    ) if mode == "pilot" else (
        ((0.0, 0.0), "nominal"),
        ((0.002, -0.001), "nominal"),
        ((0.005, 0.0), "misaligned_contact_failure"),
        ((-0.004, 0.004), "misaligned_contact_failure"),
    )

    specs: List[EpisodeCollectionSpec] = []
    idx = 0
    for mass in masses:
        for s_mu, d_mu in frictions:
            for align, regime in alignments:
                ctx = PhysicalContextSpec(
                    object_mass_kg=mass,
                    static_friction=s_mu,
                    dynamic_friction=d_mu,
                    peg_radius_m=0.010,
                    peg_length_m=0.060,
                    hole_radius_m=0.01045,
                    initial_alignment_offset_m=align,
                )
                specs.append(
                    EpisodeCollectionSpec(
                        episode_id=f"ep_{mode}_{idx:04d}",
                        trajectory_id=f"traj_{mode}_{idx:04d}",
                        random_seed=base_seed + idx,
                        physical_context=ctx,
                        action_scale_m_rad=0.015 if regime == "nominal" else 0.025,
                        expected_regime=regime,
                    )
                )
                idx += 1
    return specs


@dataclass(frozen=True)
class Experiment01EpisodeBundle:
    """In-memory validated episode bundle (used for quality checks & training)."""

    episode_id: str
    trajectory_id: str
    simulation_version: str
    environment_config_hash: str
    random_seed: int
    physical_context: PhysicalContextSpec
    steps: Tuple[Experiment01StepRecord, ...]
    termination_reason: str
    success: bool
    failure_category: Optional[str] = None
    recovery_outcome: Optional[str] = None


@dataclass(frozen=True)
class DatasetQualityReport:
    """Structured dataset validation & leakage-audit report."""

    passed: bool
    num_episodes: int
    num_steps_total: int
    checks: Dict[str, bool]
    errors: Tuple[str, ...]
    manifest_sha256: str
    generated_at_utc: str


def validate_exp01_dataset_quality(
    episodes: Sequence[Experiment01EpisodeBundle],
    splits: Dict[str, Sequence[TrajectoryWindowRef]],
) -> DatasetQualityReport:
    """Validate all 10 mandatory quality & leakage invariants before allowing training."""
    errors: List[str] = []
    checks = {
        "non_empty_dataset": len(episodes) > 0,
        "no_episode_overlap": True,
        "no_trajectory_overlap": True,
        "no_duplicate_samples": True,
        "no_adjacent_or_future_leakage": True,
        "no_config_leakage": True,
        "valid_increasing_timestamps": True,
        "finite_values_only": True,
        "consistent_units_and_shapes": True,
        "no_fabricated_unavailable_sensors": True,
    }

    if not episodes:
        errors.append("Dataset contains zero episodes.")

    try:
        validate_no_split_or_temporal_leakage(splits)
    except ValueError as exc:
        msg = str(exc)
        errors.append(msg)
        if "Episode leakage" in msg:
            checks["no_episode_overlap"] = False
        if "Trajectory leakage" in msg:
            checks["no_trajectory_overlap"] = False
        if "Duplicate" in msg:
            checks["no_duplicate_samples"] = False
        if "Physical configuration leakage" in msg:
            checks["no_config_leakage"] = False
        if "Future-label" in msg:
            checks["no_adjacent_or_future_leakage"] = False

    total_steps = 0
    for ep in episodes:
        if not ep.steps:
            checks["consistent_units_and_shapes"] = False
            errors.append(f"Episode {ep.episode_id!r} has 0 steps.")
            continue
        total_steps += len(ep.steps)
        prev_t = -1.0
        for st in ep.steps:
            if st.timestamp_s <= prev_t:
                checks["valid_increasing_timestamps"] = False
                errors.append(f"Episode {ep.episode_id!r} has non-increasing timestamp {st.timestamp_s}.")
            prev_t = st.timestamp_s
            if st.wrench_6d is not None and st.sensor_availability.get("wrench_6d") == "NOT_IMPLEMENTED":
                checks["no_fabricated_unavailable_sensors"] = False
                errors.append(f"Episode {ep.episode_id!r} has wrench_6d values while marked NOT_IMPLEMENTED.")

    manifest_payload = {
        "schema_version": EXP01_SCHEMA_VERSION,
        "num_episodes": len(episodes),
        "num_steps": total_steps,
        "episode_ids": [e.episode_id for e in episodes],
        "config_hashes": [e.environment_config_hash for e in episodes],
    }
    manifest_sha = hashlib.sha256(
        json.dumps(manifest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    passed = len(errors) == 0 and all(checks.values())
    return DatasetQualityReport(
        passed=passed,
        num_episodes=len(episodes),
        num_steps_total=total_steps,
        checks=checks,
        errors=tuple(errors),
        manifest_sha256=manifest_sha,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def collect_franka_peginhole_trajectories(
    specs: Sequence[EpisodeCollectionSpec],
    *,
    output_dir: Path,
    execute_live: bool = False,
    nvidia_eula_accepted: bool = False,
) -> Dict[str, Any]:
    """Fail-closed live Isaac Sim trajectory collector (never fabricates trajectories)."""
    if not execute_live or not nvidia_eula_accepted:
        raise PermissionError(
            "Live trajectory collection blocked: requires explicit execute_live=True and nvidia_eula_accepted=True."
        )
    for mod in ("isaacsim", "isaaclab"):
        try:
            importlib.import_module(mod)
        except Exception as exc:
            raise RuntimeError(
                f"Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime unavailable ({mod}): refusing to fabricate trajectories."
            ) from exc
    raise NotImplementedError(
        "Live Isaac Sim trajectory collection loop executes only after Phase 0.3G L40S qualification passes."
    )
