"""Automated dataset qualification & zero-leakage manifest CLI (Phase 1.6)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

from probe1_world_model.dataset_adapter import CanonicalEpisode, qualify_episode


def _episode_fingerprint(ep: CanonicalEpisode) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(ep.q_rad, dtype=np.float64).tobytes())
    h.update(np.asarray(ep.q_target_rad, dtype=np.float64).tobytes())
    return h.hexdigest()


def qualify_dataset_and_splits(
    episodes: Sequence[CanonicalEpisode],
    splits: Optional[Dict[str, Sequence[CanonicalEpisode]]] = None,
) -> Dict[str, Any]:
    """Run all automated qualification checks across episodes and optional train/val/test splits."""
    errors: List[str] = []
    per_episode: List[Dict[str, Any]] = []
    seen_fingerprints: Dict[str, str] = {}
    duplicates: List[Dict[str, str]] = []

    if not episodes:
        return {"passed": False, "errors": ["Dataset is empty."], "num_episodes": 0, "episodes": []}

    for ep in episodes:
        rep = qualify_episode(ep)
        per_episode.append(rep)
        if not rep["passed"]:
            errors.extend([f"{ep.episode_id}: {e}" for e in rep["errors"]])
        fp = _episode_fingerprint(ep)
        if fp in seen_fingerprints:
            duplicates.append({"episode_id": ep.episode_id, "duplicate_of": seen_fingerprints[fp]})
            errors.append(f"Duplicate episode detected: {ep.episode_id} duplicates {seen_fingerprints[fp]}.")
        else:
            seen_fingerprints[fp] = ep.episode_id

    split_report: Dict[str, Any] = {"checked": False}
    if splits is not None:
        ep_sets: Dict[str, Set[str]] = {k: {e.episode_id for e in v} for k, v in splits.items()}
        cfg_sets: Dict[str, Set[str]] = {k: {e.config_id for e in v} for k, v in splits.items()}
        ep_overlap = False
        cfg_overlap = False
        names = sorted(ep_sets.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                if ep_sets[a] & ep_sets[b]:
                    ep_overlap = True
                    errors.append(f"Episode leakage between '{a}' and '{b}': {sorted(ep_sets[a] & ep_sets[b])}.")
                if cfg_sets[a] & cfg_sets[b]:
                    cfg_overlap = True
                    errors.append(f"Config leakage between '{a}' and '{b}': {sorted(cfg_sets[a] & cfg_sets[b])}.")
        split_report = {
            "checked": True,
            "counts": {k: len(v) for k, v in splits.items()},
            "episode_leakage": ep_overlap,
            "config_leakage": cfg_overlap,
        }

    manifest_hash = hashlib.sha256(
        json.dumps(
            {
                "episode_ids": sorted(e.episode_id for e in episodes),
                "source_hashes": {e.episode_id: e.source_hashes for e in episodes},
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "schema_version": "probe1_p16_dataset_qualification_v1.0",
        "passed": len(errors) == 0,
        "num_episodes": len(episodes),
        "duplicates": duplicates,
        "split_audit": split_report,
        "manifest_sha256": manifest_hash,
        "episodes": per_episode,
        "errors": errors,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Qualify a Phase 1.6 pilot plan or episode manifest.")
    parser.add_argument("--plan-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    plan = json.loads(args.plan_manifest.read_text(encoding="utf-8"))
    eps = plan.get("episodes", [])
    seeds = [e["seed"] for e in eps]
    ids = [e["episode_id"] for e in eps]
    errors: List[str] = []
    if len(seeds) != len(set(seeds)):
        errors.append("Duplicate seeds detected in pilot plan.")
    if len(ids) != len(set(ids)):
        errors.append("Duplicate episode_ids detected in pilot plan.")
    report = {
        "schema_version": "probe1_p16_plan_qualification_v1.0",
        "passed": len(errors) == 0 and len(eps) > 0,
        "num_episodes": len(eps),
        "scenario_counts": plan.get("scenario_counts", {}),
        "simulator_data_collected": bool(plan.get("simulator_data_collected", False)),
        "unique_seeds": len(set(seeds)),
        "unique_episode_ids": len(set(ids)),
        "errors": errors,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
