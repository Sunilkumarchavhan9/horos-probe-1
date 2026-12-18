"""HOROS PROBE-1 — Scientific Dataset Qualification Criteria & Reporting.

Structural validation (HDF5 schema, timestamps, SHA-256 manifest, split disjointness)
is necessary but NOT sufficient. This module evaluates whether a collected dataset is
scientifically qualified for world-model training and evaluation under two distinct
qualification profiles:
- Insertion-model qualification (`insertion_qualification`)
- Recovery-model qualification (`recovery_qualification`)

Contact is never inferred solely from controller operational mode; real filtered
peg-wall contact force measurements (`contact_net_force_n`) are validated per episode
for availability, free-air sanity, threshold/persistence, and controller-transition
consistency.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np

from probe1_3d.isaac_live_scene import compute_peg_tip_pos_w
from probe1_3d.probe1_data_adapter import (
    build_causal_training_windows,
    load_hdf5_episode_for_probe1,
    split_episodes_by_config,
)


def _max_consecutive_true(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for val in mask:
        if bool(val):
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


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
    min_contact_persistence_frames: int = 1,
    min_episodes_for_qualification: int = 12,
) -> Dict[str, Any]:
    """Compute the scientific qualification report for a collected HDF5 dataset directory."""
    d_dir = Path(dataset_dir)
    if not d_dir.exists() or not d_dir.is_dir():
        return {
            "scientifically_qualified": False,
            "insertion_model_qualified": False,
            "recovery_model_qualified": False,
            "status": "BLOCKED",
            "reason": f"Dataset directory missing: {d_dir}",
        }

    h5_files = sorted(d_dir.glob("*.h5")) + sorted(d_dir.glob("*.hdf5"))
    if not h5_files:
        return {
            "scientifically_qualified": False,
            "insertion_model_qualified": False,
            "recovery_model_qualified": False,
            "status": "BLOCKED",
            "reason": f"No HDF5 files found in {d_dir}",
        }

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
    real_contact_episodes = 0
    real_contact_frames_total = 0
    false_controller_contact_episodes: List[str] = []
    measured_contact_without_transition_episodes: List[str] = []
    invalid_or_missing_contact_episodes: List[str] = []
    free_air_max_force_n = 0.0
    free_air_violations = 0

    valid_recovery_outcome_episodes = 0
    failure_triggering_episodes = 0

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
        rec_labels = (
            np.asarray(ep.recovery_labels, dtype=np.int64)
            if ep.recovery_labels is not None
            else np.zeros_like(modes)
        )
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
            rec_outcome = f.attrs.get("recovery_outcome") or m_rec.get("recovery_outcome")
            has_valid_rec_outcome = bool(rec_outcome and str(rec_outcome).strip() not in ("", "None", "null"))
            if has_valid_rec_outcome:
                valid_recovery_outcome_episodes += 1
            if term_reason in ("high_contact_jam", "contact_without_insertion") or np.any(rec_labels > 0) or (np.any(modes == 4) and has_valid_rec_outcome):
                failure_triggering_episodes += 1
            if not np.any(rec_labels > 0) and np.any(modes == 4) and has_valid_rec_outcome:
                stage_episode_counts["recovery"] += 1
                stage_frame_counts["recovery"] += int(np.sum(modes == 4))

            outcome_dist[ep_outcome] = outcome_dist.get(ep_outcome, 0) + 1
            termination_dist[term_reason] = termination_dist.get(term_reason, 0) + 1

            # Real contact validation (never infer contact solely from operational mode)
            cf_ds = (
                obs["contact_net_force_n"]
                if "contact_net_force_n" in obs
                else (priv["contact_net_force_n"] if "contact_net_force_n" in priv else None)
            )
            c_avail = cf_ds is not None
            has_valid_sensor = False
            ep_has_real_contact = False
            if c_avail:
                cf = np.asarray(cf_ds, dtype=np.float32)
                if cf.ndim == 2 and cf.shape[0] == n_frames and bool(np.isfinite(cf).all()):
                    has_valid_sensor = True
                    contact_sensor_available_eps += 1
                    norms = np.linalg.norm(cf, axis=-1)
                    contact_mask = norms >= contact_force_threshold_n
                    max_persist = _max_consecutive_true(contact_mask)
                    n_contact_frames = int(np.sum(contact_mask))
                    real_contact_frames_total += n_contact_frames
                    ep_has_real_contact = max_persist >= int(min_contact_persistence_frames)
                    if ep_has_real_contact:
                        real_contact_episodes += 1

                    # Free-air frames: early approach frames (mode == 0) before contact
                    free_air_mask = (modes == 0) & (np.arange(n_frames) < max(1, n_frames // 4))
                    if np.any(free_air_mask):
                        fa_max = float(np.max(norms[free_air_mask]))
                        free_air_max_force_n = max(free_air_max_force_n, fa_max)
                        if fa_max > free_air_force_max_n:
                            free_air_violations += 1

                    # Transition consistency:
                    # 1. Controller entered contact mode (2) without measured force
                    if np.any(modes == 2) and not np.any(contact_mask):
                        false_controller_contact_episodes.append(ep.episode_id)
                    # 2. Persistent real contact measured without controller transition (2/3/recovery)
                    if ep_has_real_contact and not (
                        np.any(modes == 2)
                        or np.any(modes == 3)
                        or np.any(rec_labels > 0)
                        or (np.any(modes == 4) and has_valid_rec_outcome)
                    ):
                        measured_contact_without_transition_episodes.append(ep.episode_id)
                else:
                    invalid_or_missing_contact_episodes.append(ep.episode_id)
            else:
                invalid_or_missing_contact_episodes.append(ep.episode_id)
                if np.any(modes == 2):
                    false_controller_contact_episodes.append(ep.episode_id)

            # Actual peg-tip insertion depth
            obj_pos_key = "obj_pos_m" if "obj_pos_m" in priv else "object_pos_m"
            obj_quat_key = "obj_quat_wxyz" if "obj_quat_wxyz" in priv else "object_quat_wxyz"
            obj_pos = np.asarray(priv[obj_pos_key], dtype=np.float32)
            obj_quat = np.asarray(priv[obj_quat_key], dtype=np.float32)
            ep_depths = [
                float(
                    hole_mouth_z_m
                    - float(compute_peg_tip_pos_w(obj_pos[i], obj_quat[i], peg_length_m=peg_length_m)[2])
                )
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

    common_missing: List[str] = []
    if len(episodes) < min_episodes_for_qualification:
        common_missing.append(f"insufficient_episodes:{len(episodes)}<{min_episodes_for_qualification}")
    if len(unique_configs) < 3 or not split_separation.get("disjoint", False):
        common_missing.append("invalid_or_non_disjoint_splits")
    if usable_windows["train"] == 0 or usable_windows["val"] == 0:
        common_missing.append(
            f"insufficient_causal_windows(history_len={history_len},horizon={horizon})"
        )
    if contact_sensor_available_eps < len(episodes):
        common_missing.append("incomplete_contact_sensor_availability")
    if free_air_violations > 0:
        common_missing.append("free_air_contact_force_violation")
    if false_controller_contact_episodes:
        common_missing.append("false_controller_contact_without_measured_force")
    if measured_contact_without_transition_episodes:
        common_missing.append("measured_contact_without_controller_transition")

    # Profile A: Insertion-model qualification
    insertion_missing = list(common_missing)
    if stage_episode_counts["approach"] == 0:
        insertion_missing.append("missing_stage:approach")
    if stage_episode_counts["alignment"] == 0:
        insertion_missing.append("missing_stage:alignment")
    if real_contact_episodes == 0:
        insertion_missing.append("missing_real_contact")
    if stage_episode_counts["insertion"] == 0:
        insertion_missing.append("missing_stage:insertion")
    if outcome_dist.get("SUCCESS", 0) == 0:
        insertion_missing.append("missing_outcome:SUCCESS")
    if not max_insertion_depths or max(max_insertion_depths) <= 0.0:
        insertion_missing.append("no_positive_peg_tip_insertion_depth")

    insertion_qualified = len(insertion_missing) == 0

    # Profile B: Recovery-model qualification
    recovery_missing = list(common_missing)
    if real_contact_episodes == 0 and failure_triggering_episodes == 0:
        recovery_missing.append("missing_contact_or_failure_trigger")
    if stage_episode_counts["recovery"] == 0:
        recovery_missing.append("missing_stage:recovery")
    if valid_recovery_outcome_episodes == 0:
        recovery_missing.append("missing_valid_recovery_outcomes")

    recovery_qualified = len(recovery_missing) == 0

    missing_transitions = sorted(set(insertion_missing + recovery_missing))

    return {
        "scientifically_qualified": bool(insertion_qualified),
        "insertion_model_qualified": bool(insertion_qualified),
        "recovery_model_qualified": bool(recovery_qualified),
        "status": (
            "SCIENTIFICALLY_QUALIFIED"
            if insertion_qualified
            else "SCIENTIFICALLY_INCOMPLETE"
        ),
        "insertion_qualification": {
            "qualified": bool(insertion_qualified),
            "missing_requirements": insertion_missing,
        },
        "recovery_qualification": {
            "qualified": bool(recovery_qualified),
            "missing_requirements": recovery_missing,
        },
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
        "contact_validation": {
            "contact_force_threshold_n": contact_force_threshold_n,
            "min_contact_persistence_frames": min_contact_persistence_frames,
            "real_contact_episodes": real_contact_episodes,
            "real_contact_frames_total": real_contact_frames_total,
            "false_controller_contact_episodes": false_controller_contact_episodes,
            "measured_contact_without_transition_episodes": measured_contact_without_transition_episodes,
            "invalid_or_missing_contact_episodes": invalid_or_missing_contact_episodes,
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
