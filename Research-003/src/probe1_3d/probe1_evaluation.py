"""Evaluation baselines, calibration, contact/risk metrics, and held-out generalization for PROBE-1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from probe1_3d.probe1_data_adapter import (
    STATE_SLICES_37D,
    Probe1WindowDataset,
)
from probe1_3d.probe1_pytorch_world_model import (
    Probe1ModelConfig,
    Probe1PyTorchWorldModel,
)
from probe1_3d.probe1_training_pipeline import (
    TrainOnlyNormalizer,
    _restore_normalizer_state,
    evaluate_probe1_prediction,
)


def predict_persistence_baseline(
    obs_seq: np.ndarray,
    horizon: int,
    *,
    state_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Repeat the last observed state x_t across 1..H with unit std."""
    last_state = obs_seq[:, -1, :state_dim]
    pred_mean = np.repeat(last_state[:, None, :], horizon, axis=1).astype(np.float32)
    pred_std = np.ones_like(pred_mean, dtype=np.float32)
    return pred_mean, pred_std


class SimpleLinearDynamicsBaseline:
    """Ridge-regressed one-step linear transition baseline rolled out over horizon H."""

    def __init__(self, *, l2_reg: float = 1e-2) -> None:
        self.l2_reg = float(l2_reg)
        self.weights: Optional[np.ndarray] = None
        self.residual_std: Optional[np.ndarray] = None

    def fit(self, train_ds: Probe1WindowDataset) -> "SimpleLinearDynamicsBaseline":
        n_win = train_ds.inputs.obs_history.shape[0]
        if n_win == 0:
            raise ValueError("Cannot fit SimpleLinearDynamicsBaseline on empty training dataset.")
        x_last = train_ds.inputs.obs_history[:, -1, : train_ds.target_states.shape[-1]]
        u_first = train_ds.inputs.actions[:, 0, :]
        ctx = train_ds.inputs.context if train_ds.inputs.context is not None else np.zeros((n_win, 0), dtype=np.float32)
        feats = np.concatenate([x_last, u_first, ctx, np.ones((n_win, 1), dtype=np.float32)], axis=-1)
        targets = train_ds.target_states[:, 0, :] - x_last
        xtx = feats.T @ feats + self.l2_reg * np.eye(feats.shape[1], dtype=np.float64)
        self.weights = np.linalg.solve(xtx, feats.T @ targets).astype(np.float32)
        pred_delta = feats @ self.weights
        residuals = targets - pred_delta
        self.residual_std = np.maximum(np.std(residuals, axis=0), 1e-3).astype(np.float32)
        return self

    def predict(
        self,
        obs_seq: np.ndarray,
        action_seq: np.ndarray,
        context: np.ndarray,
        *,
        horizon: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.weights is None or self.residual_std is None:
            raise RuntimeError("SimpleLinearDynamicsBaseline must be fitted before predict().")
        state_dim = self.weights.shape[1]
        cur = obs_seq[:, -1, :state_dim].copy()
        preds: List[np.ndarray] = []
        stds: List[np.ndarray] = []
        ones = np.ones((obs_seq.shape[0], 1), dtype=np.float32)
        for h_idx in range(horizon):
            u_h = action_seq[:, h_idx, :]
            feats = np.concatenate([cur, u_h, context, ones], axis=-1)
            cur = cur + (feats @ self.weights)
            preds.append(cur.copy())
            stds.append(np.broadcast_to(self.residual_std * np.sqrt(float(h_idx + 1)), cur.shape).copy())
        return np.stack(preds, axis=1).astype(np.float32), np.stack(stds, axis=1).astype(np.float32)


def compute_uncertainty_calibration(
    pred_mean: np.ndarray,
    pred_std: np.ndarray,
    target: np.ndarray,
) -> Dict[str, float]:
    """Compute Gaussian z-score empirical 1-sigma/2-sigma coverage and calibration error."""
    safe_std = np.maximum(pred_std, 1e-6)
    z = np.abs(target - pred_mean) / safe_std
    cov_1 = float(np.mean(z <= 1.0))
    cov_2 = float(np.mean(z <= 2.0))
    # Ideal normal coverage: 1-sigma ~ 0.6827, 2-sigma ~ 0.9545
    cal_err = 0.5 * (abs(cov_1 - 0.6827) + abs(cov_2 - 0.9545))
    return {
        "coverage_1sigma": cov_1,
        "coverage_2sigma": cov_2,
        "calibration_error": float(cal_err),
    }


def evaluate_predictions_full(
    *,
    pred_mean: np.ndarray,
    pred_std: np.ndarray,
    target: np.ndarray,
    horizons: Sequence[int] = (1, 3, 5, 10),
    pred_mode_logits: Optional[np.ndarray] = None,
    target_modes: Optional[np.ndarray] = None,
    pred_risk_probs: Optional[np.ndarray] = None,
    target_risk: Optional[np.ndarray] = None,
    config_hashes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute full horizon, robot/object, contact, risk, calibration, and held-out config metrics."""
    base = evaluate_probe1_prediction(pred_mean, pred_std, target, horizons=horizons)
    calibration = compute_uncertainty_calibration(pred_mean, pred_std, target)

    # Robot vs object state error across full rollout
    q_err = float(np.sqrt(np.mean((pred_mean[:, :, STATE_SLICES_37D["joint_positions_rad"]] - target[:, :, STATE_SLICES_37D["joint_positions_rad"]]) ** 2)))
    dq_err = float(np.sqrt(np.mean((pred_mean[:, :, STATE_SLICES_37D["joint_velocities_rad_s"]] - target[:, :, STATE_SLICES_37D["joint_velocities_rad_s"]]) ** 2)))
    obj_vel_err = float(np.sqrt(np.mean((pred_mean[:, :, STATE_SLICES_37D["obj_lin_vel_m_s"]] - target[:, :, STATE_SLICES_37D["obj_lin_vel_m_s"]]) ** 2)))

    # Contact-mode accuracy when labels exist
    contact_metrics: Dict[str, Any] = {"available": False, "reason": "no_mode_predictions_or_labels"}
    if pred_mode_logits is not None and target_modes is not None and target_modes.size > 0:
        valid_mask = target_modes >= 0
        if np.any(valid_mask):
            pred_cls = np.argmax(pred_mode_logits, axis=-1)
            acc = float(np.mean(pred_cls[valid_mask] == target_modes[valid_mask]))
            contact_metrics = {
                "available": True,
                "contact_mode_accuracy": acc,
                "num_valid_steps": int(np.sum(valid_mask)),
            }

    # Risk prediction only when both positive and negative labels exist
    risk_metrics: Dict[str, Any] = {"available": False, "reason": "insufficient_or_single_class_risk_labels"}
    if pred_risk_probs is not None and target_risk is not None and target_risk.size > 0:
        y_true = (target_risk.reshape(-1) > 0.5).astype(np.int32)
        if np.any(y_true == 1) and np.any(y_true == 0):
            y_prob = pred_risk_probs.reshape(-1)
            y_pred = (y_prob >= 0.5).astype(np.int32)
            tp = int(np.sum((y_pred == 1) & (y_true == 1)))
            fp = int(np.sum((y_pred == 1) & (y_true == 0)))
            fn = int(np.sum((y_pred == 0) & (y_true == 1)))
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2.0 * prec * rec) / max(1e-8, prec + rec) if (prec + rec) > 0 else 0.0
            risk_metrics = {
                "available": True,
                "accuracy": float(np.mean(y_pred == y_true)),
                "f1": float(f1),
                "positive_rate": float(np.mean(y_true)),
            }

    per_config: Dict[str, Dict[str, float]] = {}
    if config_hashes is not None and len(config_hashes) == pred_mean.shape[0]:
        for cfg in sorted(set(config_hashes)):
            idx = [i for i, c in enumerate(config_hashes) if c == cfg]
            mse_c = float(np.mean((pred_mean[idx] - target[idx]) ** 2))
            per_config[cfg] = {"num_windows": len(idx), "state_mse": mse_c, "state_rmse": float(np.sqrt(mse_c))}

    return {
        **base,
        "calibration": calibration,
        "robot_state": {"joint_pos_rmse_rad": q_err, "joint_vel_rmse_rad_s": dq_err},
        "object_motion": {"obj_lin_vel_rmse_m_s": obj_vel_err},
        "contact_prediction": contact_metrics,
        "risk_prediction": risk_metrics,
        "per_config_generalization": per_config,
    }


def load_probe1_checkpoint(
    checkpoint_path: Path,
    *,
    device: str = "cpu",
) -> Tuple[Probe1PyTorchWorldModel, TrainOnlyNormalizer, Dict[str, Any]]:
    """Restore Probe1PyTorchWorldModel and its fitted TrainOnlyNormalizer from a checkpoint."""
    if torch is None:
        raise ImportError("PyTorch is required to load PROBE-1 checkpoints.")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    raw_cfg = ckpt.get("config") or ckpt.get("model_config")
    raw_sd = ckpt.get("state_dict") or ckpt.get("model_state_dict")
    model_cfg = Probe1ModelConfig(**raw_cfg)
    model = Probe1PyTorchWorldModel(model_cfg).to(device)
    model.load_state_dict(raw_sd)
    model.eval()
    normalizer = _restore_normalizer_state(ckpt["normalizer_state"])
    return model, normalizer, ckpt


def evaluate_split_against_baselines(
    *,
    split_name: str,
    dataset: Probe1WindowDataset,
    model: Probe1PyTorchWorldModel,
    normalizer: TrainOnlyNormalizer,
    linear_baseline: Optional[SimpleLinearDynamicsBaseline] = None,
    device: str = "cpu",
    horizons: Sequence[int] = (1, 3, 5, 10),
) -> Dict[str, Any]:
    """Evaluate Persistence, Simple Linear Baseline, and PROBE-1 model on one split."""
    n_win = dataset.inputs.obs_history.shape[0]
    if n_win == 0:
        return {"split": split_name, "num_windows": 0, "status": "EMPTY_SPLIT"}
    if torch is None:
        raise ImportError("PyTorch is required for model evaluation.")

    horizon = dataset.target_states.shape[1]
    state_dim = dataset.target_states.shape[2]
    cfg_hashes = list(dataset.config_ids)
    ctx_arr = (
        dataset.inputs.context
        if dataset.inputs.context is not None
        else np.zeros((n_win, 0), dtype=np.float32)
    )

    # 1. Persistence baseline
    p_mean, p_std = predict_persistence_baseline(dataset.inputs.obs_history, horizon, state_dim=state_dim)
    pers_metrics = evaluate_predictions_full(
        pred_mean=p_mean,
        pred_std=p_std,
        target=dataset.target_states,
        horizons=horizons,
        config_hashes=cfg_hashes,
    )

    # 2. Simple linear dynamics baseline
    lin_metrics: Optional[Dict[str, Any]] = None
    if linear_baseline is not None:
        l_mean, l_std = linear_baseline.predict(
            dataset.inputs.obs_history, dataset.inputs.actions, ctx_arr, horizon=horizon
        )
        lin_metrics = evaluate_predictions_full(
            pred_mean=l_mean,
            pred_std=l_std,
            target=dataset.target_states,
            horizons=horizons,
            config_hashes=cfg_hashes,
        )

    # 3. Proposed PROBE-1 PyTorch world model
    model.eval()
    norm_in = normalizer.transform_input(dataset.inputs)
    with torch.no_grad():
        obs_t = torch.from_numpy(norm_in.obs_history).to(device=device, dtype=torch.float32)
        act_t = torch.from_numpy(norm_in.actions).to(device=device, dtype=torch.float32)
        ctx_t = (
            torch.from_numpy(norm_in.context).to(device=device, dtype=torch.float32)
            if norm_in.context is not None
            else None
        )
        out = model.forward(obs_t, act_t, ctx_t)
        pred_mean = (
            out["predicted_states"].detach().cpu().numpy() * normalizer.state_std[None, None, :]
            + normalizer.state_mean[None, None, :]
        )
        pred_std = out["state_uncertainty_std"].detach().cpu().numpy() * normalizer.state_std[None, None, :]
        mode_logits = out["mode_logits"].detach().cpu().numpy() if "mode_logits" in out else None
        risk_probs = (
            torch.sigmoid(out["failure_logits"]).detach().cpu().numpy() if "failure_logits" in out else None
        )

    masked_modes = np.where(dataset.mode_mask > 0.5, dataset.target_modes, -1)
    probe1_metrics = evaluate_predictions_full(
        pred_mean=pred_mean,
        pred_std=pred_std,
        target=dataset.target_states,
        horizons=horizons,
        pred_mode_logits=mode_logits,
        target_modes=masked_modes,
        pred_risk_probs=risk_probs,
        target_risk=dataset.target_failures if np.any(dataset.failure_mask > 0.5) else None,
        config_hashes=cfg_hashes,
    )

    return {
        "split": split_name,
        "num_windows": n_win,
        "baselines": {
            "persistence": pers_metrics,
            "simple_linear": lin_metrics,
            "probe1_world_model": probe1_metrics,
        },
    }
