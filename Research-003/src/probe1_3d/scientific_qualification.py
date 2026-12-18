"""HOROS PROBE-1 — Scientific Dataset Qualification Criteria & Reporting.

Structural validation (HDF5 schema, timestamps, SHA-256 manifest, split disjointness)
is necessary but NOT sufficient. This module evaluates whether a collected dataset is
scientifically qualified for world-model training and evaluation:
- Episode count, duration, and valid observation frames
- Stage/regime coverage across the collection (approach, alignment, contact, insertion, recovery)
- Outcome and termination distribution
- Free-air contact-force sanity and contact sensor availability
- Actual peg-tip insertion depth
- Configuration diversity and train/val/test separation
- Usable causal windows for (history_len=10, horizon=10)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

from probe1_3d.isaac_live_scene import compute_peg_tip_pos_w
from probe1_3d.probe1_data_adapter import (
    build_causal_training_windows,
    load_hdf5_episode_for_probe1,
    split_episodes_by_config,
)


def evaluate_scientific_dataset_qualification(
    dataset_dir: Path,
    *,
    manifest_path: Optional[Path] = None,
    history_len: int = 10,
    horizon: int = 10,
    hole_mouth_z_m: float = 0.035,
    peg_length_m: float = 0.060,
    free_air_force_max_n: float = 0.5,
    contact_force_threshold_n: float = 0.5,
) -> Dict[str, Any]:
    """Compute the scientific qualification report for a collected HDF5 dataset directory."""
    d_dir = Path(dataset_dir)
    if not d_dir.exists() or not d_dir.is_dir():
        return {
            "scientifically_qualified": False,
            "status": "BLOCKED",
            "reason": f"Dataset directory missing: {d_dir}",
        }

    h5_files = sorted(d_dir.glob("*.h5")) + sorted(d_dir.glob("*.hdf5"))
    if not h5_files:
        return {
            "scientifically_qualified": False,
            "status": "BLOCKED",
            "reason": f"No HDF5 files found in {d_dir}",
        }

    # Optional manifest lookup for outcome/termination metadata
    resolved_manifest = manifest_path
    if resolved_manifest is None:
        for cand in (d_dir / "collection_manifest.json", d_dir.parent / "collection_manifest.json"):
            if cand.exists():
                resolved_manifest = cand
                break
    manifest_episodes: Dict[str, Dict[str, Any]] = {}
    if resolved_manifest is not None and resolved_manifest.exists():
        try:
            m_obj = json.loads(resolved_manifest.read_text(encoding="utf-8"))
            for rec in m_obj.get("episodes") or []:
                if "episode_id" in rec:
                    manifest_episodes[str(rec["episode_id"])] = rec
        except Exception:
            pass

    episodes = []
    durations_s: List[float] = []
    total_obs_frames = 0
    stage_episode_counts = {
        "approach": 0,
        "alignment": 0,
        "contact": 0,
        "insertion": 0,
        "recovery": 0,
    }
    stage_frame_counts = {
        "approach": 0,
        "alignment": 0,
        "contact": 0,
        "insertion": 0,
        "recovery": 0,
    }
    outcome_dist: Dict[str, int] = {}
    termination_dist: Dict[str, int] = {}
    contact_sensor_available_eps = 0
    free_air_max_force_n = 0.0
    free_air_violations = 0
    max_insertion_depths: List[float] = []
    final_insertion_depths: List[float] = []
    unique_configs: set[str] = set()
    unique_masses: set[float] = set()
    unique_frictions: set[Tuple[float, float]] = set()
    unique_alignments: set[Tuple[float, float]] = set()

    for fp in h5_files:
        ep = load_hdf5_episode_for_probe1(fp)
        episodes.append(ep)
        unique_configs.add(ep.config_id)
        if ep.context_available and ep.context.shape[0] >= 7:
            unique_masses.add(round(float(ep.context[0]), 6))
            unique_frictions.add((round(float(ep.context[1]), 6), round(float(ep.context[2]), 6)))
            unique_alignments.add((round(float(ep.context[5]), 6), round(float(ep.context[6]), 6)))

        n_frames = int(ep.timestamps_s.shape[0])
        total_obs_frames += n_frames
        if n_frames > 0:
            durations_s.append(float(ep.timestamps_s[-1]))

        modes = np.asarray(ep.task_stages, dtype=np.int64)
        rec_labels = np.asarray(ep.recovery_labels, dtype=np.int64) if ep.recovery_labels is not None else np.zeros_like(modes)
        if np.any(modes == 0):
            stage_episode_counts["approach"] += 1
        stage_frame_counts["approach"] += int(np.sum(modes == 0))
        if np.any(modes == 1):
            stage_episode_counts["alignment"] += 1
        stage_frame_counts["alignment"] += int(np.sum(modes == 1))
        if np.any(modes == 2):
            stage_episode_counts["contact"] += 1
        stage_frame_counts["contact"] += int(np.sum(modes == 2))
        if np.any(modes == 3):
            stage_episode_counts["insertion"] += 1
        stage_frame_counts["insertion"] += int(np.sum(modes == 3))
        if np.any(rec_labels > 0):
            stage_episode_counts["recovery"] += 1
        stage_frame_counts["recovery"] += int(np.sum(rec_labels > 0))

        with h5py.File(fp, "r") as f:
            obs = f["observables"]
            priv = f["privileged_targets"]
            m_rec = manifest_episodes.get(ep.episode_id, {})
            ep_outcome = str(
                f.attrs.get("episode_outcome")
                or m_rec.get("episode_outcome")
                or ("SUCCESS" if bool(f.attrs.get("success", False)) else "FAILED")
            )
            term_reason = str(
                f.attrs.get("termination_reason")
                or m_rec.get("termination_reason")
                or "unknown"
            )
            outcome_dist[ep_outcome] = outcome_dist.get(ep_outcome, 0) + 1
            termination_dist[term_reason] = termination_dist.get(term_reason, 0) + 1

            # Contact sensor availability & free-air sanity
            c_avail = ep.label_availability.get("contact_labels") == "AVAILABLE" or (
                "contact_net_force_n" in obs
            )
            if c_avail and "contact_net_force_n" in obs:
                cf = np.asarray(obs["contact_net_force_n"], dtype=np.float32)
                if bool(np.isfinite(cf).all()):
                    contact_sensor_available_eps += 1
                    norms = np.linalg.norm(cf, axis=-1)
                    if np.any(norms >= contact_force_threshold_n) and stage_episode_counts["contact"] == 0:
                        # Real contact observed even if controller hadn't entered mode 2
                        pass
                    # Free-air frames: early approach frames (mode == 0) before any contact
                    free_air_mask = (modes == 0) & (np.arange(n_frames) < max(1, n_frames // 4))
                    if np.any(free_air_mask):
                        fa_max = float(np.max(norms[free_air_mask]))
                        free_air_max_force_n = max(free_air_max_force_n, fa_max)
                        if fa_max > free_air_force_max_n:
                            free_air_violations += 1

            # Actual peg-tip insertion depth
            obj_pos_key = "obj_pos_m" if "obj_pos_m" in priv else "object_pos_m"
            obj_quat_key = "obj_quat_wxyz" if "obj_quat_wxyz" in priv else "object_quat_wxyz"
            obj_pos = np.asarray(priv[obj_pos_key], dtype=np.float32)
            obj_quat = np.asarray(priv[obj_quat_key], dtype=np.float32)
            ep_depths = [
                float(hole_mouth_z_m - float(compute_peg_tip_pos_w(obj_pos[i], obj_quat[i], peg_length_m=peg_length_m)[2]))
                for i in range(obj_pos.shape[0])
            ]
            if ep_depths:
                max_insertion_depths.append(max(ep_depths))
                final_insertion_depths.append(ep_depths[-1])

    # Split separation and usable causal windows for history_len=10, horizon=10
    split_separation: Dict[str, Any] = {"disjoint": False, "train": {}, "val": {}, "test": {}}
    usable_windows: Dict[str, int] = {"train": 0, "val": 0, "test": 0, "total": 0}
    try:
        splits = split_episodes_by_config(episodes, require_full_60_configs=False)
        train_cfgs = {e.config_id for e in splits["train"]}
        val_cfgs = {e.config_id for e in splits["val"]}
        test_cfgs = {e.config_id for e in splits["test"]}
        disjoint = (
            train_cfgs.isdisjoint(val_cfgs)
            and train_cfgs.isdisjoint(test_cfgs)
            and val_cfgs.isdisjoint(test_cfgs)
        )
        split_separation = {
            "disjoint": disjoint,
            "train": {"episodes": len(splits["train"]), "unique_configs": len(train_cfgs)},
            "val": {"episodes": len(splits["val"]), "unique_configs": len(val_cfgs)},
            "test": {"episodes": len(splits["test"]), "unique_configs": len(test_cfgs)},
        }
        for s_name in ("train", "val", "test"):
            if splits[s_name]:
                try:
                    w_ds = build_causal_training_windows(
                        splits[s_name], history_len=history_len, horizon=horizon
                    )
                    usable_windows[s_name] = int(w_ds.inputs.obs_history.shape[0])
                except ValueError:
                    usable_windows[s_name] = 0
        usable_windows["total"] = usable_windows["train"] + usable_windows["val"] + usable_windows["test"]
    except Exception as exc:
        split_separation["error"] = str(exc)

    missing_transitions: List[str] = []
    for stage_name in ("approach", "alignment", "contact", "insertion", "recovery"):
        if stage_episode_counts[stage_name] == 0:
            missing_transitions.append(f"missing_stage:{stage_name}")
    if outcome_dist.get("SUCCESS", 0) == 0:
        missing_transitions.append("missing_outcome:SUCCESS")
    if usable_windows["total"] == 0:
        missing_transitions.append(f"insufficient_frames_for_causal_window(history_len={history_len},horizon={horizon})")
    if contact_sensor_available_eps < len(episodes):
        missing_transitions.append("incomplete_contact_sensor_availability")
    if free_air_violations > 0:
        missing_transitions.append("free_air_contact_force_violation")

    scientifically_qualified = (
        len(episodes) >= 12
        and len(unique_configs) >= 3
        and split_separation.get("disjoint", False)
        and usable_windows["train"] > 0
        and usable_windows["val"] > 0
        and contact_sensor_available_eps == len(episodes)
        and free_air_violations == 0
        and stage_episode_counts["approach"] > 0
        and stage_episode_counts["alignment"] > 0
        and stage_episode_counts["contact"] > 0
        and stage_episode_counts["insertion"] > 0
    )

    return {
        "scientifically_qualified": bool(scientifically_qualified),
        "status": "SCIENTIFICALLY_QUALIFIED" if scientifically_qualified else "SCIENTIFICALLY_INCOMPLETE",
        "episode_count": len(episodes),
        "episode_duration_s": {
            "min": round(min(durations_s), 6) if durations_s else 0.0,
            "max": round(max(durations_s), 6) if durations_s else 0.0,
            "mean": round(sum(durations_s) / len(durations_s), 6) if durations_s else 0.0,
        },
        "total_valid_obs_frames": total_obs_frames,
        "stage_coverage": {
            "episode_counts": stage_episode_counts,
            "frame_counts": stage_frame_counts,
        },
        "outcome_distribution": outcome_dist,
        "termination_distribution": termination_dist,
        "free_air_contact_sanity": {
            "max_free_air_force_n": round(free_air_max_force_n, 6),
            "threshold_n": free_air_force_max_n,
            "violations": free_air_violations,
            "passed": free_air_violations == 0,
        },
        "contact_sensor_availability": {
            "available_episodes": contact_sensor_available_eps,
            "total_episodes": len(episodes),
            "all_available": contact_sensor_available_eps == len(episodes),
        },
        "peg_tip_insertion_depth_m": {
            "max_across_episodes": round(max(max_insertion_depths), 6) if max_insertion_depths else 0.0,
            "final_max_m": round(max(final_insertion_depths), 6) if final_insertion_depths else 0.0,
            "final_min_m": round(min(final_insertion_depths), 6) if final_insertion_depths else 0.0,
        },
        "configuration_diversity": {
            "unique_configs": len(unique_configs),
            "unique_masses": len(unique_masses),
            "unique_frictions": len(unique_frictions),
            "unique_alignments": len(unique_alignments),
        },
        "split_separation": split_separation,
        "usable_causal_windows": {
            "history_len": history_len,
            "horizon": horizon,
            **usable_windows,
        },
        "missing_transitions": missing_transitions,
    }
