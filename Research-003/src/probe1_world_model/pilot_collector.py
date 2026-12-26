"""Deterministic 100-episode Franka pilot collector CLI (Phase 1.6).

Generates 20 episodes in each of 5 scenario families (100 total):
  1. nominal_approach
  2. single_joint_excitation
  3. multi_joint_coordinated
  4. initial_and_target_perturbation
  5. safe_contact_approach_retract

Dry-run mode emits the complete reproducible pilot manifest without invoking Isaac Sim.
Live mode fails closed (exit code 2, ``SIMULATOR_RUNTIME_BLOCKED``) when Isaac Sim 5.1.0 /
Isaac Lab 2.3.2 is unavailable — never fabricates simulator data.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCENARIO_FAMILIES: Tuple[str, ...] = (
    "nominal_approach",
    "single_joint_excitation",
    "multi_joint_coordinated",
    "initial_and_target_perturbation",
    "safe_contact_approach_retract",
)

PILOT_EPISODES_PER_FAMILY = 20
PILOT_BASE_SEED = 3402026
ACCEPTED_CONTROLLER_COMMIT = "e6fe623991d75dbd87630bd0a3560fccd5a14315"


@dataclass(frozen=True)
class PilotEpisodeSpec:
    episode_id: str
    config_id: str
    scenario_family: str
    seed: int
    horizon_steps: int
    control_hz: int
    obs_hz: int
    physics_dt_s: float
    decimation: int
    peg_mass_kg: float
    static_friction: float
    dynamic_friction: float
    hole_offset_xy_m: Tuple[float, float]
    excitation_joint: Optional[int]
    controller_commit: str = ACCEPTED_CONTROLLER_COMMIT


def build_100_episode_pilot_plan(
    *,
    episodes_per_family: int = PILOT_EPISODES_PER_FAMILY,
    base_seed: int = PILOT_BASE_SEED,
    horizon_steps: int = 400,
) -> List[PilotEpisodeSpec]:
    """Build deterministic 5 x 20 = 100 episode pilot matrix with bounded physical variations."""
    if episodes_per_family < 1 or horizon_steps < 20:
        raise ValueError("Invalid episodes_per_family or horizon_steps.")
    rng = np.random.default_rng(base_seed)
    masses = (0.25, 0.30, 0.35, 0.40, 0.45)
    frictions = ((0.30, 0.25), (0.45, 0.38), (0.55, 0.48), (0.70, 0.60))

    specs: List[PilotEpisodeSpec] = []
    ep_idx = 0
    for fam in SCENARIO_FAMILIES:
        for k in range(episodes_per_family):
            seed = int(base_seed + ep_idx)
            mass = masses[(ep_idx + k) % len(masses)]
            s_mu, d_mu = frictions[(ep_idx // 2 + k) % len(frictions)]
            ox = round(float(rng.uniform(-0.015, 0.015)), 5)
            oy = round(float(rng.uniform(-0.015, 0.015)), 5)
            exc_joint = (k % 7) if fam == "single_joint_excitation" else None
            specs.append(
                PilotEpisodeSpec(
                    episode_id=f"p16_{fam}_{k:02d}",
                    config_id=f"cfg_{fam}_{k:02d}_m{int(mass*1000)}_mu{int(s_mu*100)}",
                    scenario_family=fam,
                    seed=seed,
                    horizon_steps=horizon_steps,
                    control_hz=100,
                    obs_hz=20,
                    physics_dt_s=0.002,
                    decimation=5,
                    peg_mass_kg=mass,
                    static_friction=s_mu,
                    dynamic_friction=d_mu,
                    hole_offset_xy_m=(ox, oy),
                    excitation_joint=exc_joint,
                )
            )
            ep_idx += 1
    return specs


def detect_isaac_lab_runtime() -> Dict[str, Any]:
    """Read-only runtime check for Isaac Sim 5.1.0 / Isaac Lab 2.3.2."""
    has_isaacsim = importlib.util.find_spec("isaacsim") is not None
    has_isaaclab = importlib.util.find_spec("isaaclab") is not None
    return {
        "isaacsim_available": has_isaacsim,
        "isaaclab_available": has_isaaclab,
        "ready": bool(has_isaacsim and has_isaaclab),
    }


def write_pilot_plan_manifest(output_path: Path, specs: List[PilotEpisodeSpec]) -> Dict[str, Any]:
    payload = {
        "schema_version": "probe1_p16_pilot_plan_v1.0",
        "mode": "dry_run_plan_only",
        "simulator_data_collected": False,
        "num_episodes": len(specs),
        "scenario_counts": {
            fam: sum(1 for s in specs if s.scenario_family == fam) for fam in SCENARIO_FAMILIES
        },
        "controller_commit": ACCEPTED_CONTROLLER_COMMIT,
        "episodes": [asdict(s) for s in specs],
    }
    raw = json.dumps(payload, indent=2, sort_keys=True)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    payload["plan_sha256"] = digest
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return {"output_path": str(output_path), "plan_sha256": digest, "num_episodes": len(specs)}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 Phase 1.6 100-episode pilot collector.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Emit reproducible pilot plan manifest without launching simulator.")
    mode.add_argument("--live", action="store_true", help="Check/run against live Isaac Sim 5.1.0 / Isaac Lab 2.3.2 (fails closed if absent).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes-per-family", type=int, default=PILOT_EPISODES_PER_FAMILY)
    parser.add_argument("--base-seed", type=int, default=PILOT_BASE_SEED)
    args = parser.parse_args(argv)

    specs = build_100_episode_pilot_plan(
        episodes_per_family=args.episodes_per_family,
        base_seed=args.base_seed,
    )
    if args.dry_run:
        res = write_pilot_plan_manifest(args.output_dir / "pilot_plan_manifest.json", specs)
        print(json.dumps({"status": "DRY_RUN_COMPLETE", **res}, indent=2))
        return 0

    rt = detect_isaac_lab_runtime()
    if not rt["ready"]:
        print(
            json.dumps(
                {
                    "status": "SIMULATOR_RUNTIME_BLOCKED",
                    "runtime": rt,
                    "reason": "Isaac Sim 5.1.0 / Isaac Lab 2.3.2 is unavailable in this environment. Refusing to fabricate simulator data.",
                    "planned_episodes": len(specs),
                },
                indent=2,
            )
        )
        return 2

    print(
        json.dumps(
            {
                "status": "SIMULATOR_RUNTIME_DETECTED_NOT_AUTHORIZED",
                "reason": "Live collection requires separate explicit owner authorization.",
                "planned_episodes": len(specs),
            },
            indent=2,
        )
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
