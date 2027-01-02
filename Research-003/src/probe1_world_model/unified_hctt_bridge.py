"""HOROS PROBE-1 — Phase 1→2 Bridge: Unified Contract → FrankaHCTTWorldModel + Baselines.

Connects ``probe1_unified_embodied_v1.0`` episodes directly to the existing
``FrankaHCTTWorldModel`` backbone (reusing Research-002 HCTT-256) with:
- Strict causal windowing (zero future-information leakage).
- Zero fabricated ``wrench_6d`` (passed as ``hist_wrenches=None`` with all-``False`` mask).
- Masked contact-force evaluation targets (``NaN`` preserved where invalid).
- Persistence and constant-velocity kinematic baselines.
- Multi-horizon state/velocity/contact/uncertainty metrics.
- Episode-level train/val/test split isolation audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from probe1_world_model.franka_task_contract import (
    FRANKA_ACTION_DIM,
    FRANKA_HISTORY_HORIZON,
    FRANKA_MAX_FUTURE_HORIZON,
    FRANKA_PREDICTION_HORIZONS,
    FRANKA_STATE_DIM,
)
from probe1_world_model.unified_embodied_contract import (
    UNIFIED_CONTRACT_VERSION,
    UnifiedEpisodeRecord,
    batch_observable_steps,
)


@dataclass(frozen=True)
class UnifiedCausalWindow:
    """Strictly causal single window with disjoint history [t-H+1..t] and future [t+1..t+F]."""

    episode_id: str
    anchor_step_idx: int
    anchor_timestamp_ns: int
    hist_states: np.ndarray          # (H_hist, 14) float32
    hist_mask: np.ndarray            # (H_hist,) bool
    hist_prev_actions: np.ndarray    # (H_hist, 7) float32
    future_actions: np.ndarray       # (H_fut, 7) float32
    future_action_mask: np.ndarray   # (H_fut,) bool
    target_states: np.ndarray        # (H_fut, 14) float32
    target_normal_w: np.ndarray      # (H_fut, 3) float32 (NaN where invalid)
    target_friction_w: np.ndarray    # (H_fut, 3) float32 (NaN where invalid)
    target_resultant_w: np.ndarray   # (H_fut, 3) float32 (NaN where invalid)
    mask_normal: np.ndarray          # (H_fut,) bool
    mask_friction: np.ndarray        # (H_fut,) bool
    mask_resultant: np.ndarray       # (H_fut,) bool
    mask_wrench_6d: np.ndarray       # (H_hist,) bool — ALWAYS False in v1.0


def build_unified_causal_windows(
    record: UnifiedEpisodeRecord,
    *,
    history_horizon: int = FRANKA_HISTORY_HORIZON,
    future_horizon: int = FRANKA_MAX_FUTURE_HORIZON,
) -> List[UnifiedCausalWindow]:
    """Construct causal windows from a ``UnifiedEpisodeRecord`` (rejects non-monotonic timestamps)."""
    if record.contract_version != UNIFIED_CONTRACT_VERSION:
        raise ValueError(
            f"Unsupported contract_version {record.contract_version!r}; expected {UNIFIED_CONTRACT_VERSION!r}."
        )
    steps = record.observable_steps
    if len(steps) < history_horizon + future_horizon:
        raise ValueError(
            f"Episode {record.episode_id!r} too short ({len(steps)} steps) for "
            f"history={history_horizon} + future={future_horizon}."
        )
    # Verify strictly monotonic causal timestamps across entire episode
    for i in range(1, len(steps)):
        if steps[i].timestamp_ns <= steps[i - 1].timestamp_ns:
            raise ValueError(
                f"Non-monotonic timestamp in episode {record.episode_id!r} at step {i}: "
                f"{steps[i].timestamp_ns} <= {steps[i - 1].timestamp_ns}"
            )

    batched = batch_observable_steps(steps)
    states_14 = np.concatenate([batched["joint_pos_rad"], batched["joint_vel_rad_s"]], axis=-1).astype(np.float32)
    actions_7 = batched["action_q_target_rad"].astype(np.float32)
    timestamps = batched["timestamp_ns"]

    windows: List[UnifiedCausalWindow] = []
    for anchor in range(history_horizon - 1, len(steps) - future_horizon):
        h_slice = slice(anchor - history_horizon + 1, anchor + 1)
        f_slice = slice(anchor + 1, anchor + 1 + future_horizon)
        windows.append(
            UnifiedCausalWindow(
                episode_id=record.episode_id,
                anchor_step_idx=int(steps[anchor].control_step_idx),
                anchor_timestamp_ns=int(timestamps[anchor]),
                hist_states=states_14[h_slice].copy(),
                hist_mask=np.ones((history_horizon,), dtype=bool),
                hist_prev_actions=actions_7[h_slice].copy(),
                future_actions=actions_7[f_slice].copy(),
                future_action_mask=np.ones((future_horizon,), dtype=bool),
                target_states=states_14[f_slice].copy(),
                target_normal_w=batched["contact_normal_force_w"][f_slice].copy(),
                target_friction_w=batched["contact_friction_force_w"][f_slice].copy(),
                target_resultant_w=batched["contact_resultant_force_w"][f_slice].copy(),
                mask_normal=batched["mask_normal"][f_slice].copy(),
                mask_friction=batched["mask_friction"][f_slice].copy(),
                mask_resultant=batched["mask_resultant"][f_slice].copy(),
                mask_wrench_6d=np.zeros((history_horizon,), dtype=bool),
            )
        )
    return windows


def adapt_windows_to_franka_hctt_batch(
    windows: Sequence[UnifiedCausalWindow],
    *,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Pack causal windows into the exact tensor dict expected by ``FrankaHCTTWorldModel.forward``."""
    if not windows:
        raise ValueError("windows must be non-empty.")
    return {
        "hist_states": torch.from_numpy(np.stack([w.hist_states for w in windows], axis=0)).to(device=device, dtype=torch.float32),
        "hist_mask": torch.from_numpy(np.stack([w.hist_mask for w in windows], axis=0)).to(device=device, dtype=torch.bool),
        "hist_prev_actions": torch.from_numpy(np.stack([w.hist_prev_actions for w in windows], axis=0)).to(device=device, dtype=torch.float32),
        "future_actions": torch.from_numpy(np.stack([w.future_actions for w in windows], axis=0)).to(device=device, dtype=torch.float32),
        "future_action_mask": torch.from_numpy(np.stack([w.future_action_mask for w in windows], axis=0)).to(device=device, dtype=torch.bool),
        # Genuine 6-axis wrench unavailable in v1.0 — NEVER fabricate zeros!
        "hist_wrenches": None,
        "hist_wrench_mask": torch.from_numpy(np.stack([w.mask_wrench_6d for w in windows], axis=0)).to(device=device, dtype=torch.bool),
        "target_states": torch.from_numpy(np.stack([w.target_states for w in windows], axis=0)).to(device=device, dtype=torch.float32),
        "target_normal_w": torch.from_numpy(np.stack([w.target_normal_w for w in windows], axis=0)).to(device=device, dtype=torch.float32),
        "target_friction_w": torch.from_numpy(np.stack([w.target_friction_w for w in windows], axis=0)).to(device=device, dtype=torch.float32),
        "target_resultant_w": torch.from_numpy(np.stack([w.target_resultant_w for w in windows], axis=0)).to(device=device, dtype=torch.float32),
        "mask_normal": torch.from_numpy(np.stack([w.mask_normal for w in windows], axis=0)).to(device=device, dtype=torch.bool),
        "mask_friction": torch.from_numpy(np.stack([w.mask_friction for w in windows], axis=0)).to(device=device, dtype=torch.bool),
        "mask_resultant": torch.from_numpy(np.stack([w.mask_resultant for w in windows], axis=0)).to(device=device, dtype=torch.bool),
    }


def predict_persistence_baseline(hist_states: torch.Tensor, future_horizon: int) -> torch.Tensor:
    """Zero-velocity persistence baseline: repeats anchor state ``hist_states[:, -1, :]``."""
    anchor = hist_states[:, -1:, :]
    return anchor.repeat(1, future_horizon, 1)


def predict_constant_velocity_baseline(
    hist_states: torch.Tensor,
    *,
    dt_s: float = 0.01,
    future_horizon: int = FRANKA_MAX_FUTURE_HORIZON,
) -> torch.Tensor:
    """Analytical kinematic baseline: ``q(t+k)=q(t)+dq(t)*k*dt_s``, ``dq(t+k)=dq(t)``."""
    q0 = hist_states[:, -1:, :7]
    dq0 = hist_states[:, -1:, 7:14]
    steps = torch.arange(1, future_horizon + 1, device=hist_states.device, dtype=hist_states.dtype).view(1, future_horizon, 1)
    q_pred = q0 + dq0 * (steps * float(dt_s))
    dq_pred = dq0.repeat(1, future_horizon, 1)
    return torch.cat([q_pred, dq_pred], dim=-1)


def evaluate_multistep_predictions(
    pred_states: torch.Tensor,
    target_states: torch.Tensor,
    *,
    pred_logvar: Optional[torch.Tensor] = None,
    horizons: Sequence[int] = FRANKA_PREDICTION_HORIZONS,
    pred_normal_w: Optional[torch.Tensor] = None,
    target_normal_w: Optional[torch.Tensor] = None,
    mask_normal: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute per-horizon RMSE (rad, rad/s), optional Gaussian NLL, and masked contact RMSE."""
    h_fut = pred_states.shape[1]
    per_horizon: Dict[str, Dict[str, Any]] = {}
    for h in horizons:
        if 1 <= h <= h_fut:
            idx = h - 1
            err_q = pred_states[:, idx, :7] - target_states[:, idx, :7]
            err_dq = pred_states[:, idx, 7:14] - target_states[:, idx, 7:14]
            entry: Dict[str, Any] = {
                "q_rmse_rad": float(torch.sqrt(torch.mean(err_q ** 2)).item()),
                "dq_rmse_rad_s": float(torch.sqrt(torch.mean(err_dq ** 2)).item()),
            }
            if pred_logvar is not None:
                lv = torch.clamp(pred_logvar[:, idx, :], min=-10.0, max=6.0)
                var = torch.exp(lv)
                err = pred_states[:, idx, :] - target_states[:, idx, :]
                nll = 0.5 * (lv + (err ** 2) / var)
                entry["gaussian_nll"] = float(torch.mean(nll).item())
            if pred_normal_w is not None and target_normal_w is not None and mask_normal is not None:
                m = mask_normal[:, idx]
                if bool(m.any().item()):
                    err_f = pred_normal_w[:, idx, :][m] - target_normal_w[:, idx, :][m]
                    entry["contact_normal_rmse_n"] = float(torch.sqrt(torch.mean(err_f ** 2)).item())
                else:
                    entry["contact_normal_rmse_n"] = None
            per_horizon[f"h{h}"] = entry
    return {
        "horizons_evaluated": list(per_horizon.keys()),
        "per_horizon": per_horizon,
    }


def audit_episode_split_isolation(
    train_episode_ids: Sequence[str],
    val_episode_ids: Sequence[str],
    test_episode_ids: Sequence[str],
) -> Dict[str, Any]:
    """Fail-closed episode-level split check preventing train/val/test leakage."""
    tr, va, te = set(train_episode_ids), set(val_episode_ids), set(test_episode_ids)
    overlaps = {
        "train_val": sorted(tr & va),
        "train_test": sorted(tr & te),
        "val_test": sorted(va & te),
    }
    clean = all(len(v) == 0 for v in overlaps.values())
    return {
        "split_clean": clean,
        "counts": {"train": len(tr), "val": len(va), "test": len(te)},
        "overlaps": overlaps,
    }
