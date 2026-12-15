"""Canonical Phase 0.4.8 Data Adapter, HDF5 Loader, and Label-Masking Contract for HOROS PROBE-1.

Resolves the 34D vs 37D state representation explicitly:
Canonical physical state is 37D (`CANONICAL_STATE_FEATURES_37D`):
  0..7   joint_positions_rad (7, rad)
  7..14  joint_velocities_rad_s (7, rad/s)
  14..17 ee_pos_m (3, m, env world frame)
  17..21 ee_quat_wxyz (4, unitless, normalized w>=0 hemisphere)
  21..24 ee_vel_m_s (3, m/s)
  24..27 obj_pos_m (3, m, env world frame)
  27..31 obj_quat_wxyz (4, unitless, normalized w>=0 hemisphere)
  31..34 obj_lin_vel_m_s (3, m/s)
  34..37 obj_ang_vel_rad_s (3, rad/s)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np

from probe1_3d.experiment01_protocol import Experiment01StepRecord, PhysicalContextSpec
from probe1_3d.world_model_interface import WorldModelInput

CANONICAL_STATE_DIM = 37
CANONICAL_ACTION_DIM = 7
CANONICAL_CONTEXT_DIM = 8

CANONICAL_STATE_FEATURES_37D: Tuple[str, ...] = (
    *(f"joint_pos_rad_{i}" for i in range(7)),
    *(f"joint_vel_rad_s_{i}" for i in range(7)),
    "ee_pos_x_m", "ee_pos_y_m", "ee_pos_z_m",
    "ee_quat_w", "ee_quat_x", "ee_quat_y", "ee_quat_z",
    "ee_vel_x_m_s", "ee_vel_y_m_s", "ee_vel_z_m_s",
    "obj_pos_x_m", "obj_pos_y_m", "obj_pos_z_m",
    "obj_quat_w", "obj_quat_x", "obj_quat_y", "obj_quat_z",
    "obj_lin_vel_x_m_s", "obj_lin_vel_y_m_s", "obj_lin_vel_z_m_s",
    "obj_ang_vel_x_rad_s", "obj_ang_vel_y_rad_s", "obj_ang_vel_z_rad_s",
)

STATE_SLICES_37D: Dict[str, slice] = {
    "joint_positions_rad": slice(0, 7),
    "joint_velocities_rad_s": slice(7, 14),
    "ee_pos_m": slice(14, 17),
    "ee_quat_wxyz": slice(17, 21),
    "ee_vel_m_s": slice(21, 24),
    "obj_pos_m": slice(24, 27),
    "obj_quat_wxyz": slice(27, 31),
    "obj_lin_vel_m_s": slice(31, 34),
    "obj_ang_vel_rad_s": slice(34, 37),
}


def normalize_quat_wxyz(quat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize wxyz quaternion(s) to unit norm with canonical w >= 0 hemisphere."""
    q = np.asarray(quat, dtype=np.float32).copy()
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion last dim 4, got {q.shape}.")
    if not bool(np.isfinite(q).all()):
        raise ValueError("Quaternion contains non-finite values.")
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    if bool((norms < eps).any()):
        raise ValueError("Zero-norm quaternion encountered.")
    q = q / norms
    sign = np.where(q[..., :1] < 0.0, -1.0, 1.0).astype(np.float32)
    return q * sign


def context_spec_to_vector(ctx: PhysicalContextSpec) -> np.ndarray:
    """Encode PhysicalContextSpec into canonical 8D float32 conditioning vector."""
    return np.array(
        [
            ctx.object_mass_kg,
            ctx.static_friction,
            ctx.dynamic_friction,
            ctx.peg_radius_m,
            ctx.peg_length_m,
            ctx.hole_radius_m,
            ctx.initial_alignment_offset_m[0],
            ctx.initial_alignment_offset_m[1],
        ],
        dtype=np.float32,
    )


def step_record_to_state_37d(step: Experiment01StepRecord) -> np.ndarray:
    """Pack an Experiment01StepRecord into the canonical 37D state vector."""
    ee_q = normalize_quat_wxyz(step.ee_quat_wxyz)
    obj_q = normalize_quat_wxyz(step.obj_quat_wxyz)
    vec = np.concatenate(
        [
            np.asarray(step.joint_positions_rad, dtype=np.float32).reshape(7),
            np.asarray(step.joint_velocities_rad_s, dtype=np.float32).reshape(7),
            np.asarray(step.ee_pos_m, dtype=np.float32).reshape(3),
            ee_q.reshape(4),
            np.asarray(step.ee_vel_m_s, dtype=np.float32).reshape(3),
            np.asarray(step.obj_pos_m, dtype=np.float32).reshape(3),
            obj_q.reshape(4),
            np.asarray(step.obj_lin_vel_m_s, dtype=np.float32).reshape(3),
            np.asarray(step.obj_ang_vel_rad_s, dtype=np.float32).reshape(3),
        ],
        axis=0,
    )
    if vec.shape != (CANONICAL_STATE_DIM,) or not bool(np.isfinite(vec).all()):
        raise ValueError(f"Invalid 37D state vector shape={vec.shape}.")
    return vec


@dataclass(frozen=True)
class Probe1EpisodeData:
    """In-memory canonical episode representation with explicit label availability."""

    episode_id: str
    config_id: str
    timestamps_s: np.ndarray          # (T,)
    states_37d: np.ndarray            # (T, 37)
    actions: np.ndarray               # (T, action_dim)
    context: np.ndarray               # (8,)
    task_stages: np.ndarray           # (T,) int64 (operational_mode 0..4; NOT contact ground truth)
    contact_events: Optional[np.ndarray] = None  # (T,) int64 or None if UNAVAILABLE
    failure_labels: Optional[np.ndarray] = None  # (T,) float32 or None if UNAVAILABLE
    recovery_labels: Optional[np.ndarray] = None # (T,) float32 or None (NOT_IMPLEMENTED)
    label_availability: Dict[str, str] = field(
        default_factory=lambda: {
            "states_37d": "AVAILABLE",
            "task_stages": "AVAILABLE",
            "contact_events": "NOT_AVAILABLE",
            "failure_labels": "NOT_AVAILABLE",
            "recovery_labels": "NOT_IMPLEMENTED",
        }
    )


@dataclass(frozen=True)
class Probe1WindowDataset:
    """Causal multi-horizon training/evaluation windows with explicit label masks."""

    inputs: WorldModelInput
    target_states: np.ndarray        # (N, H, 37)
    target_modes: np.ndarray         # (N, H) int64 (masked out when mode_mask == 0)
    target_failures: np.ndarray      # (N, H) float32 (masked out when failure_mask == 0)
    state_mask: np.ndarray           # (N, H) float32
    mode_mask: np.ndarray            # (N, H) float32 (1.0 only if verified contact/mode labels exist)
    failure_mask: np.ndarray         # (N, H) float32 (1.0 only if verified failure labels exist)
    episode_ids: Tuple[str, ...]
    config_ids: Tuple[str, ...]


def load_hdf5_episode_for_probe1(
    path: Path | str,
    *,
    context_spec: Optional[PhysicalContextSpec] = None,
) -> Probe1EpisodeData:
    """Load an HDF5 episode written by `save_episode_hdf5()` into canonical 37D Probe1EpisodeData."""
    p = Path(path)
    with h5py.File(p, "r") as f:
        obs = f["observables"]
        priv = f["privileged_targets"]
        episode_id = str(f.attrs["episode_id"])
        config_id = str(f.attrs.get("config_id", f.attrs.get("group_id", episode_id)))
        ts = np.asarray(obs["timestamps_s"], dtype=np.float64)
        q = np.asarray(obs["joint_pos_rad"], dtype=np.float32)
        dq = np.asarray(obs["joint_vel_rad_s"], dtype=np.float32)
        ee_pos = np.asarray(obs["ee_pos_m"], dtype=np.float32)
        ee_quat = normalize_quat_wxyz(np.asarray(obs["ee_quat_wxyz"], dtype=np.float32))
        ee_vel = np.asarray(obs["ee_vel_m_s"], dtype=np.float32)
        obj_pos = np.asarray(priv["object_pos_m"], dtype=np.float32)
        obj_quat = normalize_quat_wxyz(np.asarray(priv["object_quat_wxyz"], dtype=np.float32))
        obj_vel = (
            np.asarray(priv["object_lin_vel_m_s"], dtype=np.float32)
            if "object_lin_vel_m_s" in priv
            else np.zeros_like(obj_pos)
        )
        obj_ang = (
            np.asarray(priv["object_ang_vel_rad_s"], dtype=np.float32)
            if "object_ang_vel_rad_s" in priv
            else np.zeros_like(obj_pos)
        )
        states_37d = np.concatenate([q, dq, ee_pos, ee_quat, ee_vel, obj_pos, obj_quat, obj_vel, obj_ang], axis=-1)
        if states_37d.shape[-1] != CANONICAL_STATE_DIM:
            raise ValueError(f"Expected 37D state, got {states_37d.shape}.")

        if "actions" in obs:
            actions = np.asarray(obs["actions"], dtype=np.float32)
        elif "control_subactions" in obs:
            sub = np.asarray(obs["control_subactions"], dtype=np.float32)
            actions = sub[:, 0, :] if sub.ndim == 3 else sub
        else:
            raise KeyError("HDF5 observables missing 'actions' or 'control_subactions'.")

        task_stages = (
            np.asarray(obs["operational_mode"], dtype=np.int64)
            if "operational_mode" in obs
            else np.zeros((ts.shape[0],), dtype=np.int64)
        )
        contact_events = np.asarray(priv["contact_events"], dtype=np.int64) if "contact_events" in priv else None
        failure_labels = np.asarray(priv["failure_labels"], dtype=np.float32) if "failure_labels" in priv else None

        ctx_vec = (
            context_spec_to_vector(context_spec)
            if context_spec is not None
            else np.zeros((CANONICAL_CONTEXT_DIM,), dtype=np.float32)
        )
        avail = {
            "states_37d": "AVAILABLE",
            "task_stages": "AVAILABLE" if "operational_mode" in obs else "NOT_AVAILABLE",
            "contact_events": "AVAILABLE" if contact_events is not None else "NOT_AVAILABLE",
            "failure_labels": "AVAILABLE" if failure_labels is not None else "NOT_AVAILABLE",
            "recovery_labels": "NOT_IMPLEMENTED",
        }
        return Probe1EpisodeData(
            episode_id=episode_id,
            config_id=config_id,
            timestamps_s=ts,
            states_37d=states_37d,
            actions=actions,
            context=ctx_vec,
            task_stages=task_stages,
            contact_events=contact_events,
            failure_labels=failure_labels,
            recovery_labels=None,
            label_availability=avail,
        )


def build_causal_training_windows(
    episodes: Sequence[Probe1EpisodeData],
    *,
    history_len: int,
    horizon: int,
    use_verified_contact_labels: bool = True,
) -> Probe1WindowDataset:
    """Build strictly causal sliding windows (obs[t-k+1:t+1], act[t:t+H] -> state[t+1:t+H+1])."""
    if history_len <= 0 or horizon <= 0:
        raise ValueError("history_len and horizon must be >= 1.")

    obs_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    ctx_list: List[np.ndarray] = []
    ot_list: List[np.ndarray] = []
    at_list: List[np.ndarray] = []
    tgt_state_list: List[np.ndarray] = []
    tgt_mode_list: List[np.ndarray] = []
    tgt_fail_list: List[np.ndarray] = []
    mode_mask_list: List[np.ndarray] = []
    fail_mask_list: List[np.ndarray] = []
    ep_ids: List[str] = []
    cfg_ids: List[str] = []

    for ep in episodes:
        t_len = ep.states_37d.shape[0]
        if t_len < history_len + horizon:
            continue
        for t in range(history_len - 1, t_len - horizon):
            obs_win = ep.states_37d[t - history_len + 1 : t + 1]
            act_win = ep.actions[t : t + horizon]
            ot_win = ep.timestamps_s[t - history_len + 1 : t + 1]
            at_win = ep.timestamps_s[t : t + horizon]
            if float(ot_win[-1]) > float(at_win[0]):
                raise ValueError(f"Causal alignment violated in {ep.episode_id} at t={t}.")

            obs_list.append(obs_win)
            act_list.append(act_win)
            ctx_list.append(ep.context)
            ot_list.append(ot_win)
            at_list.append(at_win)
            tgt_state_list.append(ep.states_37d[t + 1 : t + 1 + horizon])

            if use_verified_contact_labels and ep.contact_events is not None:
                tgt_mode_list.append(ep.contact_events[t + 1 : t + 1 + horizon])
                mode_mask_list.append(np.ones((horizon,), dtype=np.float32))
            else:
                tgt_mode_list.append(np.zeros((horizon,), dtype=np.int64))
                mode_mask_list.append(np.zeros((horizon,), dtype=np.float32))

            if ep.failure_labels is not None:
                tgt_fail_list.append(ep.failure_labels[t + 1 : t + 1 + horizon])
                fail_mask_list.append(np.ones((horizon,), dtype=np.float32))
            else:
                tgt_fail_list.append(np.zeros((horizon,), dtype=np.float32))
                fail_mask_list.append(np.zeros((horizon,), dtype=np.float32))

            ep_ids.append(ep.episode_id)
            cfg_ids.append(ep.config_id)

    if not obs_list:
        raise ValueError("No valid causal windows produced for the requested history_len/horizon.")

    n = len(obs_list)
    w_in = WorldModelInput(
        obs_history=np.stack(obs_list, axis=0).astype(np.float32),
        actions=np.stack(act_list, axis=0).astype(np.float32),
        context=np.stack(ctx_list, axis=0).astype(np.float32),
        obs_timestamps_s=np.stack(ot_list, axis=0),
        action_timestamps_s=np.stack(at_list, axis=0),
    )
    return Probe1WindowDataset(
        inputs=w_in,
        target_states=np.stack(tgt_state_list, axis=0).astype(np.float32),
        target_modes=np.stack(tgt_mode_list, axis=0).astype(np.int64),
        target_failures=np.stack(tgt_fail_list, axis=0).astype(np.float32),
        state_mask=np.ones((n, horizon), dtype=np.float32),
        mode_mask=np.stack(mode_mask_list, axis=0).astype(np.float32),
        failure_mask=np.stack(fail_mask_list, axis=0).astype(np.float32),
        episode_ids=tuple(ep_ids),
        config_ids=tuple(cfg_ids),
    )


def split_episodes_by_config(
    episodes: Sequence[Probe1EpisodeData],
    *,
    seed: int = 3402026,
    train_frac: float = 40.0 / 60.0,
    val_frac: float = 10.0 / 60.0,
) -> Dict[str, List[Probe1EpisodeData]]:
    """Configuration-independent 40/10/10-style split with zero config_id or episode_id leakage."""
    by_cfg: Dict[str, List[Probe1EpisodeData]] = {}
    for ep in episodes:
        by_cfg.setdefault(ep.config_id, []).append(ep)
    cfg_ids = sorted(
        by_cfg.keys(),
        key=lambda cid: hashlib.sha256(f"{seed}:{cid}".encode("utf-8")).hexdigest(),
    )
    n_cfg = len(cfg_ids)
    if n_cfg < 3:
        raise ValueError(f"Need at least 3 distinct config_ids for train/val/test split, got {n_cfg}.")
    n_train = max(1, int(round(n_cfg * train_frac)))
    n_val = max(1, int(round(n_cfg * val_frac)))
    if n_train + n_val >= n_cfg:
        n_train = max(1, n_cfg - 2)
        n_val = 1

    train_cfgs = set(cfg_ids[:n_train])
    val_cfgs = set(cfg_ids[n_train : n_train + n_val])
    test_cfgs = set(cfg_ids[n_train + n_val :])
    return {
        "train": [ep for cid in train_cfgs for ep in by_cfg[cid]],
        "val": [ep for cid in val_cfgs for ep in by_cfg[cid]],
        "test": [ep for cid in test_cfgs for ep in by_cfg[cid]],
    }
