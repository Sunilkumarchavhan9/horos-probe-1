"""Native Franka Panda 14-D/7-D task contract & HCTT-256 data adapter (Phase 1.6).

Separately versioned from Research-002's locked ``compliant_prelift`` (23/5) and
``peg_in_hole`` (15/6) contracts — leaves ``Research-002/src/world_model_vnext/contracts.py``
and ``hctt.py`` completely untouched.

Contract ``franka_7dof_joint_state_v1.0``:
  - state_dim = 14: [q_rad (7), dq_rad_s (7)]
  - action_dim = 7: [q_target_rad (7)]
  - history_horizon = 10
  - prediction_horizons = (1, 3, 5, 10, 20)
  - Optional signals (explicit boolean masks, never fabricated):
      contact_force_n (3), wrench_6d (6), applied_joint_efforts_nm (7), contact_mode (1)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from probe1_3d.franka_peginhole_controller import (
    compute_franka_7dof_peg_tip_fk_and_jacobian,
)
from probe1_world_model.dataset_adapter import (
    HOLE_MOUTH_XYZ,
    CanonicalEpisode,
    CanonicalWindow,
    build_causal_windows,
)

FRANKA_TASK_CONTRACT_VERSION = "franka_7dof_joint_state_v1.0"
FRANKA_STATE_DIM = 14  # q_rad[7] + dq_rad_s[7]
FRANKA_ACTION_DIM = 7  # q_target_rad[7]
FRANKA_HISTORY_HORIZON = 10
FRANKA_PREDICTION_HORIZONS: Tuple[int, ...] = (1, 3, 5, 10, 20)
FRANKA_MAX_FUTURE_HORIZON = 20

OPTIONAL_SIGNAL_DIMS: Dict[str, int] = {
    "contact_force_n": 3,
    "wrench_6d": 6,
    "applied_joint_efforts_nm": 7,
    "contact_mode": 1,
}


@dataclass(frozen=True)
class FrankaTaskContract:
    """Immutable native Franka task specification for HCTT-256 integration."""

    version: str = FRANKA_TASK_CONTRACT_VERSION
    task_name: str = "franka_7dof_peginhole_joint_dynamics"
    state_dim: int = FRANKA_STATE_DIM
    action_dim: int = FRANKA_ACTION_DIM
    history_horizon: int = FRANKA_HISTORY_HORIZON
    prediction_horizons: Tuple[int, ...] = FRANKA_PREDICTION_HORIZONS
    max_future_horizon: int = FRANKA_MAX_FUTURE_HORIZON
    dt_s: float = 0.01
    optional_signal_dims: Dict[str, int] = field(default_factory=lambda: dict(OPTIONAL_SIGNAL_DIMS))


LOCKED_FRANKA_TASK_CONTRACT = FrankaTaskContract()


def pack_state_14d(q_rad: np.ndarray, dq_rad_s: np.ndarray) -> np.ndarray:
    """Pack (..., 7) joint positions and velocities into (..., 14) state vector."""
    q = np.asarray(q_rad, dtype=np.float64)
    dq = np.asarray(dq_rad_s, dtype=np.float64)
    if q.shape != dq.shape or q.shape[-1] != 7:
        raise ValueError(f"Expected matching (..., 7) shapes, got {q.shape} and {dq.shape}.")
    out = np.concatenate([q, dq], axis=-1)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values in packed 14-D Franka state.")
    return out


def derive_peg_tip_from_state(state_14d: np.ndarray) -> Dict[str, np.ndarray]:
    """Derive peg-tip position, velocity, and hole-relative position from 14-D state via FK/Jacobian."""
    arr = np.asarray(state_14d, dtype=np.float64)
    if arr.shape[-1] != FRANKA_STATE_DIM:
        raise ValueError(f"Expected last dim {FRANKA_STATE_DIM}, got {arr.shape}.")
    flat = arr.reshape(-1, FRANKA_STATE_DIM)
    n = flat.shape[0]
    tips = np.zeros((n, 3), dtype=np.float64)
    vels = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        q = flat[i, :7].astype(np.float32)
        dq = flat[i, 7:14]
        tip, jac = compute_franka_7dof_peg_tip_fk_and_jacobian(q)
        tips[i] = tip.astype(np.float64)
        vels[i] = jac.astype(np.float64) @ dq
    hole_rel = tips - HOLE_MOUTH_XYZ[None, :]
    out_shape = arr.shape[:-1] + (3,)
    return {
        "peg_tip_pos_m": tips.reshape(out_shape),
        "peg_tip_vel_m_s": vels.reshape(out_shape),
        "hole_rel_pos_m": hole_rel.reshape(out_shape),
    }


@dataclass
class TrainOnlyNormalizer14D:
    """Mean/std normalizer fitted STRICTLY on training episodes."""

    state_mean: Optional[np.ndarray] = None
    state_std: Optional[np.ndarray] = None
    action_mean: Optional[np.ndarray] = None
    action_std: Optional[np.ndarray] = None
    fitted_episode_ids: Tuple[str, ...] = ()

    def fit(self, train_episodes: Sequence[CanonicalEpisode]) -> "TrainOnlyNormalizer14D":
        if not train_episodes:
            raise ValueError("train_episodes must be non-empty.")
        states = np.concatenate([pack_state_14d(ep.q_rad, ep.dq_rad_s) for ep in train_episodes], axis=0)
        actions = np.concatenate([ep.q_target_rad for ep in train_episodes], axis=0)
        if not np.all(np.isfinite(states)) or not np.all(np.isfinite(actions)):
            raise ValueError("Non-finite values in training episodes during normalizer fit.")
        self.state_mean = np.mean(states, axis=0)
        self.state_std = np.maximum(np.std(states, axis=0), 1e-6)
        self.action_mean = np.mean(actions, axis=0)
        self.action_std = np.maximum(np.std(actions, axis=0), 1e-6)
        self.fitted_episode_ids = tuple(ep.episode_id for ep in train_episodes)
        return self

    def normalize_state(self, s: np.ndarray) -> np.ndarray:
        if self.state_mean is None or self.state_std is None:
            raise RuntimeError("Normalizer not fitted.")
        return (np.asarray(s, dtype=np.float64) - self.state_mean) / self.state_std

    def normalize_action(self, a: np.ndarray) -> np.ndarray:
        if self.action_mean is None or self.action_std is None:
            raise RuntimeError("Normalizer not fitted.")
        return (np.asarray(a, dtype=np.float64) - self.action_mean) / self.action_std


def split_episodes_by_config(
    episodes: Sequence[CanonicalEpisode],
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 3402026,
) -> Dict[str, List[CanonicalEpisode]]:
    """Deterministically split complete episodes grouped by config_id BEFORE windowing.

    Prevents both episode leakage and configuration leakage across splits.
    """
    if not episodes:
        return {"train": [], "val": [], "test": []}
    by_cfg: Dict[str, List[CanonicalEpisode]] = {}
    for ep in episodes:
        by_cfg.setdefault(ep.config_id, []).append(ep)
    cfg_ids = sorted(by_cfg.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(cfg_ids)

    n_cfg = len(cfg_ids)
    if n_cfg < 3:
        raise ValueError(f"Need at least 3 distinct config_ids for train/val/test split, got {n_cfg}.")
    n_train = max(1, min(n_cfg - 2, int(round(n_cfg * train_frac))))
    n_val = max(1, min(n_cfg - n_train - 1, int(round(n_cfg * val_frac))))

    train_cfgs = set(cfg_ids[:n_train])
    val_cfgs = set(cfg_ids[n_train : n_train + n_val])
    test_cfgs = set(cfg_ids[n_train + n_val :])
    return {
        "train": [ep for cid in sorted(train_cfgs) for ep in by_cfg[cid]],
        "val": [ep for cid in sorted(val_cfgs) for ep in by_cfg[cid]],
        "test": [ep for cid in sorted(test_cfgs) for ep in by_cfg[cid]],
    }


def build_hctt_franka_batch(
    windows: Sequence[CanonicalWindow],
    *,
    normalizer: Optional[TrainOnlyNormalizer14D] = None,
) -> Dict[str, np.ndarray]:
    """Collate canonical causal windows into HCTT-ready NumPy arrays (no future leakage)."""
    if not windows:
        raise ValueError("windows must be non-empty.")
    b = len(windows)
    h_hist = windows[0].hist_q_rad.shape[0]
    h_fut = windows[0].future_q_target_rad.shape[0]

    hist_states = np.zeros((b, h_hist, FRANKA_STATE_DIM), dtype=np.float32)
    hist_mask = np.zeros((b, h_hist), dtype=bool)
    future_actions = np.zeros((b, h_fut, FRANKA_ACTION_DIM), dtype=np.float32)
    future_action_mask = np.zeros((b, h_fut), dtype=bool)
    target_states = np.zeros((b, h_fut, FRANKA_STATE_DIM), dtype=np.float32)
    optional_masks: Dict[str, np.ndarray] = {
        k: np.zeros((b, h_fut), dtype=bool) for k in OPTIONAL_SIGNAL_DIMS
    }

    for i, w in enumerate(windows):
        s_hist = pack_state_14d(w.hist_q_rad, w.hist_dq_rad_s)
        s_tgt = pack_state_14d(w.target_q_rad, w.target_dq_rad_s)
        a_fut = w.future_q_target_rad
        if normalizer is not None:
            s_hist = normalizer.normalize_state(s_hist)
            s_tgt = normalizer.normalize_state(s_tgt)
            a_fut = normalizer.normalize_action(a_fut)
        hist_states[i] = s_hist.astype(np.float32)
        hist_mask[i] = w.hist_mask
        future_actions[i] = a_fut.astype(np.float32)
        future_action_mask[i] = w.future_action_mask
        target_states[i] = s_tgt.astype(np.float32)
        for key in OPTIONAL_SIGNAL_DIMS:
            avail = w.availability.get(key, "UNAVAILABLE")
            optional_masks[key][i] = avail == "AVAILABLE"

    return {
        "contract_version": np.array(FRANKA_TASK_CONTRACT_VERSION),
        "hist_states": hist_states,
        "hist_mask": hist_mask,
        "future_actions": future_actions,
        "future_action_mask": future_action_mask,
        "target_states": target_states,
        **{f"mask_{k}": v for k, v in optional_masks.items()},
    }
