"""Phase 0.4.3 Franka Peg-in-Hole Interaction Controller & Simulator Config Verifier.

Keeps robot control and physical parameter verification strictly separate from
world-model prediction logic. Never fabricates sensor measurements or forces
a success label when physical insertion did not occur.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from probe1_3d.experiment01_protocol import PhysicalContextSpec
from probe1_3d.isaac_live_scene import (
    HoleFixtureSpec,
    LivePegInHoleSceneSpec,
    PegRigidBodySpec,
)
from probe1_3d.isaac_peginhole_env import PhysicsMaterialConfig
from probe1_3d.trajectory_collector import EpisodeCollectionSpec

# Nominal 7-DoF Franka Panda home posture (rad) above the hole fixture at (0.50, 0.0).
FRANKA_HOME_Q_RAD = np.array(
    [0.0, -0.569, 0.0, -2.810, 0.0, 2.241, 0.785],
    dtype=np.float32,
)
NOMINAL_HOLE_CENTER_XY = (0.50, 0.0)


def episode_spec_to_scene_spec(
    ep_spec: EpisodeCollectionSpec,
    *,
    enable_cameras: bool = False,
) -> LivePegInHoleSceneSpec:
    """Convert an EpisodeCollectionSpec into a validated LivePegInHoleSceneSpec."""
    ctx = ep_spec.physical_context
    dx, dy = ctx.initial_alignment_offset_m
    hx, hy = NOMINAL_HOLE_CENTER_XY
    physics_dt = 0.002
    decimation = max(1, int(round(1.0 / (ep_spec.control_hz * physics_dt))))
    return LivePegInHoleSceneSpec(
        physics_dt=physics_dt,
        decimation=decimation,
        peg=PegRigidBodySpec(
            mass_kg=float(ctx.object_mass_kg),
            radius_m=float(ctx.peg_radius_m),
            length_m=float(ctx.peg_length_m),
            init_pos_xyz=(hx + float(dx), hy + float(dy), 0.120),
        ),
        hole=HoleFixtureSpec(
            center_xy=NOMINAL_HOLE_CENTER_XY,
            hole_radius_m=float(ctx.hole_radius_m),
        ),
        material=PhysicsMaterialConfig(
            static_friction=float(ctx.static_friction),
            dynamic_friction=float(ctx.dynamic_friction),
        ),
        enable_cameras=enable_cameras,
    )


def verify_effective_simulator_config(
    requested: PhysicalContextSpec,
    effective: Dict[str, Any],
    *,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Verify effective simulator parameters match requested PhysicalContextSpec.

    Fails closed (raises ValueError) if any requested physical parameter was not
    applied or differs beyond tolerance.
    """
    mismatches = []
    checks = {
        "object_mass_kg": (requested.object_mass_kg, effective.get("object_mass_kg")),
        "static_friction": (requested.static_friction, effective.get("static_friction")),
        "dynamic_friction": (requested.dynamic_friction, effective.get("dynamic_friction")),
        "peg_radius_m": (requested.peg_radius_m, effective.get("peg_radius_m")),
        "peg_length_m": (requested.peg_length_m, effective.get("peg_length_m")),
        "hole_radius_m": (requested.hole_radius_m, effective.get("hole_radius_m")),
    }
    for name, (req_val, eff_val) in checks.items():
        if eff_val is None or not math.isfinite(float(eff_val)) or abs(float(eff_val) - float(req_val)) > tol:
            mismatches.append(f"{name}: requested={req_val!r}, effective={eff_val!r}")

    eff_align = effective.get("initial_alignment_offset_m")
    if (
        not isinstance(eff_align, (list, tuple))
        or len(eff_align) != 2
        or any(
            not math.isfinite(float(eff_align[i]))
            or abs(float(eff_align[i]) - float(requested.initial_alignment_offset_m[i])) > tol
            for i in range(2)
        )
    ):
        mismatches.append(
            f"initial_alignment_offset_m: requested={requested.initial_alignment_offset_m!r}, effective={eff_align!r}"
        )

    if mismatches:
        raise ValueError("Effective simulator config mismatch: " + "; ".join(mismatches))

    return {
        "verified": True,
        "requested_hash": requested.config_hash(),
        "effective": dict(effective),
    }


class FrankaPegInHoleController:
    """Deterministic multi-stage joint-space controller for Experiment 01."""

    STAGE_TO_MODE = {
        "approach": 0,
        "alignment": 1,
        "contact": 2,
        "insertion": 3,
        "recovery": 4,
        "terminal": 4,
    }

    def __init__(self, *, contact_force_threshold_n: float = 0.5) -> None:
        self.contact_force_threshold_n = contact_force_threshold_n
        self._rng = np.random.default_rng(0)
        self._recovery_steps_remaining = 0

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._recovery_steps_remaining = 0

    def compute_action(
        self,
        *,
        step_idx: int,
        num_steps: int,
        q_curr: np.ndarray,
        obj_pos_m: np.ndarray,
        hole_center_xyz: Tuple[float, float, float],
        contact_force_n: Optional[np.ndarray],
        action_scale: float,
    ) -> Tuple[np.ndarray, str, int]:
        """Compute next 7-DoF joint-position target and classify task stage."""
        q_curr_arr = np.asarray(q_curr, dtype=np.float32).reshape(7)
        obj_arr = np.asarray(obj_pos_m, dtype=np.float32).reshape(3)
        hx, hy, hz = hole_center_xyz
        radial_err = float(math.hypot(float(obj_arr[0]) - hx, float(obj_arr[1]) - hy))
        force_norm = (
            float(np.linalg.norm(np.asarray(contact_force_n, dtype=np.float32)))
            if contact_force_n is not None
            else 0.0
        )
        in_contact = force_norm >= self.contact_force_threshold_n

        frac = float(step_idx) / float(max(1, num_steps - 1))
        if step_idx >= num_steps - 1:
            stage = "terminal"
        elif self._recovery_steps_remaining > 0 or (in_contact and force_norm > 25.0):
            stage = "recovery"
            if self._recovery_steps_remaining == 0:
                self._recovery_steps_remaining = 3
            else:
                self._recovery_steps_remaining -= 1
        elif in_contact and radial_err <= 0.0025:
            stage = "insertion"
        elif in_contact:
            stage = "contact"
        elif frac < 0.30:
            stage = "approach"
        else:
            stage = "alignment"

        # Deterministic downward/alignment joint-space delta profile
        delta = np.zeros((7,), dtype=np.float32)
        if stage == "approach":
            delta[1] = 0.4 * action_scale
            delta[3] = -0.5 * action_scale
            delta[5] = 0.3 * action_scale
        elif stage == "alignment":
            # Bias joint 0 toward nominal hole x/y alignment
            delta[0] = float(np.clip((hy - float(obj_arr[1])) * 2.0, -action_scale, action_scale))
            delta[1] = 0.25 * action_scale
            delta[3] = -0.25 * action_scale
        elif stage in ("contact", "insertion"):
            delta[1] = 0.20 * action_scale
            delta[3] = -0.30 * action_scale
            delta[5] = 0.15 * action_scale
        elif stage == "recovery":
            # Slight upward retraction + lateral dither
            delta[1] = -0.35 * action_scale
            delta[3] = 0.35 * action_scale
            delta[0] = float(self._rng.uniform(-0.25 * action_scale, 0.25 * action_scale))

        q_target = q_curr_arr + delta
        return q_target.astype(np.float32), stage, self.STAGE_TO_MODE[stage]


def evaluate_episode_outcome(
    *,
    obj_pos_history: Sequence[np.ndarray],
    hole_center_xyz: Tuple[float, float, float],
    hole_depth_m: float,
    clearance_m: float,
    contact_forces: Sequence[Optional[np.ndarray]],
    contact_force_threshold_n: float = 0.5,
) -> Tuple[bool, str, Optional[str], Optional[str]]:
    """Determine genuine insertion success/failure strictly from physical observations."""
    if not obj_pos_history:
        return False, "empty_trajectory", "no_observations", None

    hx, hy, hz = hole_center_xyz
    final_pos = np.asarray(obj_pos_history[-1], dtype=np.float32).reshape(3)
    radial_err = float(math.hypot(float(final_pos[0]) - hx, float(final_pos[1]) - hy))
    inserted_depth = hz - float(final_pos[2])

    had_contact = any(
        cf is not None and float(np.linalg.norm(np.asarray(cf, dtype=np.float32))) >= contact_force_threshold_n
        for cf in contact_forces
    )
    max_force = max(
        (
            float(np.linalg.norm(np.asarray(cf, dtype=np.float32)))
            for cf in contact_forces
            if cf is not None
        ),
        default=0.0,
    )

    inserted = radial_err <= max(clearance_m * 1.5, 0.002) and inserted_depth >= 0.4 * hole_depth_m
    if inserted:
        recovery_note = "recovered_after_high_force" if max_force > 25.0 else None
        return True, "insertion_completed", None, recovery_note
    if max_force > 25.0:
        return False, "high_contact_jam", "jam_or_excessive_force", "retraction_attempted"
    if had_contact:
        return False, "contact_without_insertion", "misaligned_contact", None
    return False, "horizon_reached_no_insertion", "missed_hole_or_no_contact", None
