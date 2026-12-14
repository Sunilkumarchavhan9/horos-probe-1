"""Phase 0.4.2C & 0.4.2D Dynamics Training, Checkpointing, HCTT-256 Adapter, and Benchmark.

Implements:
- TrainOnlyNormalizer (fit strictly on training split; zero val/test leakage)
- Real gradient-based optimization (AdamW + cosine LR + grad clip + early stopping)
  for MLPDynamicsPredictor & GRUDynamicsPredictor in pure NumPy (CI-compatible without torch)
- Checkpoint save/load/resume with SHA-256 provenance
- HCTT256Exp01Adapter (documents conversion & unavailable wrench_6d)
- Unified held-out benchmark comparison against PersistenceZeroDeltaBaseline
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from probe1_3d.experiment01_protocol import (
    EXP01_SCHEMA_VERSION,
    evaluate_world_model_predictions,
)
from probe1_3d.world_model_interface import (
    GRUDynamicsPredictor,
    HCTT256BaselineWrapper,
    MLPDynamicsPredictor,
    PersistenceZeroDeltaBaseline,
    WorldModelInput,
    WorldModelPrediction,
    WorldModelProtocol,
    _sigmoid,
    _silu,
    _softplus,
)


class TrainOnlyNormalizer:
    """Computes channel-wise mean/std strictly from training split tensors."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.obs_mean: Optional[np.ndarray] = None
        self.obs_std: Optional[np.ndarray] = None
        self.act_mean: Optional[np.ndarray] = None
        self.act_std: Optional[np.ndarray] = None
        self.state_mean: Optional[np.ndarray] = None
        self.state_std: Optional[np.ndarray] = None

    def fit(self, train_input: WorldModelInput, train_targets: np.ndarray) -> "TrainOnlyNormalizer":
        obs = np.asarray(train_input.obs_history, dtype=np.float64)
        act = np.asarray(train_input.actions, dtype=np.float64)
        tgt = np.asarray(train_targets, dtype=np.float64)

        self.obs_mean = obs.mean(axis=(0, 1)).astype(np.float32)
        self.obs_std = np.maximum(obs.std(axis=(0, 1)), self.eps).astype(np.float32)
        self.act_mean = act.mean(axis=(0, 1)).astype(np.float32)
        self.act_std = np.maximum(act.std(axis=(0, 1)), self.eps).astype(np.float32)
        self.state_mean = tgt.mean(axis=(0, 1)).astype(np.float32)
        self.state_std = np.maximum(tgt.std(axis=(0, 1)), self.eps).astype(np.float32)
        return self

    def transform_input(self, batch: WorldModelInput) -> WorldModelInput:
        if self.obs_mean is None or self.obs_std is None or self.act_mean is None or self.act_std is None:
            raise RuntimeError("TrainOnlyNormalizer must be fit() on training data first.")
        return WorldModelInput(
            obs_history=((batch.obs_history - self.obs_mean) / self.obs_std).astype(np.float32),
            actions=((batch.actions - self.act_mean) / self.act_std).astype(np.float32),
            context=batch.context,
            obs_timestamps_s=batch.obs_timestamps_s,
            action_timestamps_s=batch.action_timestamps_s,
        )

    def transform_targets(self, targets: np.ndarray) -> np.ndarray:
        if self.state_mean is None or self.state_std is None:
            raise RuntimeError("TrainOnlyNormalizer must be fit() on training data first.")
        return ((targets - self.state_mean) / self.state_std).astype(np.float32)

    def inverse_transform_prediction(self, pred: WorldModelPrediction) -> WorldModelPrediction:
        if self.state_mean is None or self.state_std is None:
            raise RuntimeError("TrainOnlyNormalizer must be fit() on training data first.")
        return WorldModelPrediction(
            predicted_states=(pred.predicted_states * self.state_std + self.state_mean).astype(np.float32),
            state_uncertainty_std=(pred.state_uncertainty_std * self.state_std).astype(np.float32),
            predicted_forces=pred.predicted_forces,
            predicted_modes=pred.predicted_modes,
            model_name=pred.model_name,
            availability=pred.availability,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "obs_mean": self.obs_mean.tolist() if self.obs_mean is not None else None,
            "obs_std": self.obs_std.tolist() if self.obs_std is not None else None,
            "act_mean": self.act_mean.tolist() if self.act_mean is not None else None,
            "act_std": self.act_std.tolist() if self.act_std is not None else None,
            "state_mean": self.state_mean.tolist() if self.state_mean is not None else None,
            "state_std": self.state_std.tolist() if self.state_std is not None else None,
        }


@dataclass(frozen=True)
class DynamicsTrainingConfig:
    """Hyperparameters & provenance settings for Experiment 01 dynamics training."""

    experiment_id: str
    model_name: str
    epochs: int = 20
    batch_size: int = 16
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 6
    random_seed: int = 3402026


def _gaussian_nll_and_grad(
    pred_states: np.ndarray,
    pred_std: np.ndarray,
    targets: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute Gaussian NLL loss + gradients w.r.t. (pred_states, pred_std)."""
    n_elems = float(pred_states.size)
    var = np.maximum(pred_std ** 2, 1e-6)
    diff = pred_states - targets
    loss = float((0.5 * (np.log(2.0 * np.pi * var) + (diff ** 2) / var)).mean())
    d_state = (diff / var) / n_elems
    d_std = ((1.0 / np.maximum(pred_std, 1e-3)) - (diff ** 2) / (pred_std ** 3 + 1e-9)) / n_elems
    return loss, d_state.astype(np.float32), d_std.astype(np.float32)


def _clip_grads(grads: Dict[str, np.ndarray], max_norm: float) -> Dict[str, np.ndarray]:
    total_sq = sum(float(np.sum(g ** 2)) for g in grads.values())
    norm = math.sqrt(total_sq)
    if norm > max_norm and norm > 0.0:
        scale = max_norm / norm
        return {k: (v * scale).astype(np.float32) for k, v in grads.items()}
    return grads


def _adamw_step(
    params: Dict[str, np.ndarray],
    grads: Dict[str, np.ndarray],
    m_buf: Dict[str, np.ndarray],
    v_buf: Dict[str, np.ndarray],
    step_idx: int,
    lr: float,
    weight_decay: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> None:
    for k, g in grads.items():
        if k not in m_buf:
            m_buf[k] = np.zeros_like(params[k])
            v_buf[k] = np.zeros_like(params[k])
        m_buf[k] = beta1 * m_buf[k] + (1.0 - beta1) * g
        v_buf[k] = beta2 * v_buf[k] + (1.0 - beta2) * (g * g)
        m_hat = m_buf[k] / (1.0 - beta1 ** step_idx)
        v_hat = v_buf[k] / (1.0 - beta2 ** step_idx)
        params[k] -= lr * (m_hat / (np.sqrt(v_hat) + eps) + weight_decay * params[k])


def _mlp_params(model: MLPDynamicsPredictor) -> Dict[str, np.ndarray]:
    return {
        "w1": model.w1,
        "b1": model.b1,
        "w2": model.w2,
        "b2": model.b2,
        "w_state": model.w_state,
        "w_std": model.w_std,
    }


def _gru_params(model: GRUDynamicsPredictor) -> Dict[str, np.ndarray]:
    return {
        "w_enc": model.w_enc,
        "w_z": model.w_z,
        "w_h": model.w_h,
        "w_delta": model.w_delta,
        "w_std": model.w_std,
    }


def save_dynamics_checkpoint(
    path: Path,
    *,
    model_name: str,
    params: Dict[str, np.ndarray],
    normalizer: TrainOnlyNormalizer,
    epoch: int,
    best_val_loss: float,
    history: List[Dict[str, float]],
) -> str:
    """Save model weights, normalization stats, and training state; return SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"param_{k}": v for k, v in params.items()}
    meta = {
        "model_name": model_name,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "history": history,
        "normalizer": normalizer.to_dict(),
    }
    np.savez(path, **arrays, metadata_json=np.array(json.dumps(meta)))
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def load_dynamics_checkpoint(
    path: Path,
    model: MLPDynamicsPredictor | GRUDynamicsPredictor,
) -> Dict[str, Any]:
    """Load saved weights and metadata into an existing model instance."""
    with np.load(path, allow_pickle=False) as data:
        params = _mlp_params(model) if isinstance(model, MLPDynamicsPredictor) else _gru_params(model)
        for k in params:
            params[k][:] = data[f"param_{k}"]
        meta = json.loads(str(data["metadata_json"].item()))
    return meta


def _mlp_forward_and_grads(
    model: MLPDynamicsPredictor,
    batch: WorldModelInput,
    targets: np.ndarray,
) -> Tuple[float, Dict[str, np.ndarray]]:
    b, h, s_dim = targets.shape
    parts = [batch.obs_history.reshape(b, -1).astype(np.float32), batch.actions.reshape(b, -1).astype(np.float32)]
    if model.context_dim > 0:
        ctx = (
            np.asarray(batch.context, dtype=np.float32)
            if batch.context is not None
            else np.zeros((b, model.context_dim), dtype=np.float32)
        )
        parts.append(ctx)
    x = np.concatenate(parts, axis=-1)
    z1 = x @ model.w1 + model.b1
    sig1 = _sigmoid(z1)
    h1 = z1 * sig1
    z2 = h1 @ model.w2 + model.b2
    sig2 = _sigmoid(z2)
    h2 = z2 * sig2

    states = (h2 @ model.w_state).reshape(b, h, s_dim)
    raw_std = (h2 @ model.w_std).reshape(b, h, s_dim)
    std = _softplus(raw_std) + 1e-4

    loss, d_state, d_std = _gaussian_nll_and_grad(states, std, targets)
    d_state_flat = d_state.reshape(b, h * s_dim)
    d_raw_std_flat = (d_std * _sigmoid(raw_std)).reshape(b, h * s_dim)

    gw_state = h2.T @ d_state_flat
    gw_std = h2.T @ d_raw_std_flat
    dh2 = d_state_flat @ model.w_state.T + d_raw_std_flat @ model.w_std.T
    dz2 = dh2 * (sig2 + z2 * sig2 * (1.0 - sig2))
    gw2 = h1.T @ dz2
    gb2 = dz2.sum(axis=0)
    dh1 = dz2 @ model.w2.T
    dz1 = dh1 * (sig1 + z1 * sig1 * (1.0 - sig1))
    gw1 = x.T @ dz1
    gb1 = dz1.sum(axis=0)

    grads = {
        "w1": gw1.astype(np.float32),
        "b1": gb1.astype(np.float32),
        "w2": gw2.astype(np.float32),
        "b2": gb2.astype(np.float32),
        "w_state": gw_state.astype(np.float32),
        "w_std": gw_std.astype(np.float32),
    }
    return loss, grads


def _gru_forward_and_grads(
    model: GRUDynamicsPredictor,
    batch: WorldModelInput,
    targets: np.ndarray,
) -> Tuple[float, Dict[str, np.ndarray]]:
    b, h, s_dim = targets.shape
    obs_last = batch.obs_history[:, -1, :].astype(np.float32)
    hidden0 = np.tanh(obs_last @ model.w_enc)
    cur_state = obs_last[:, :s_dim].copy()
    ctx = (
        np.asarray(batch.context, dtype=np.float32)
        if batch.context is not None
        else np.zeros((b, model.context_dim), dtype=np.float32)
    )

    caches = []
    states_list, std_list = [], []
    hidden = hidden0
    for t in range(h):
        act_t = batch.actions[:, t, :].astype(np.float32)
        step_in = np.concatenate([act_t, ctx], axis=-1) if model.context_dim > 0 else act_t
        concat = np.concatenate([step_in, hidden], axis=-1)
        z = _sigmoid(concat @ model.w_z)
        h_tilde = np.tanh(concat @ model.w_h)
        h_next = (1.0 - z) * hidden + z * h_tilde
        cur_state = cur_state + (h_next @ model.w_delta)
        raw_std = h_next @ model.w_std
        std_t = _softplus(raw_std) + 1e-4
        caches.append((concat, z, h_tilde, hidden, h_next, raw_std))
        states_list.append(cur_state.copy())
        std_list.append(std_t)
        hidden = h_next

    pred_states = np.stack(states_list, axis=1)
    pred_std = np.stack(std_list, axis=1)
    loss, d_states, d_stds = _gaussian_nll_and_grad(pred_states, pred_std, targets)

    gw_delta = np.zeros_like(model.w_delta)
    gw_std = np.zeros_like(model.w_std)
    gw_z = np.zeros_like(model.w_z)
    gw_h = np.zeros_like(model.w_h)
    dh_next = np.zeros_like(hidden0)
    d_cur_state = np.zeros((b, s_dim), dtype=np.float32)

    for t in range(h - 1, -1, -1):
        concat, z, h_tilde, h_prev, h_next, raw_std = caches[t]
        d_cur_state = d_cur_state + d_states[:, t, :]
        d_raw_std = d_stds[:, t, :] * _sigmoid(raw_std)
        gw_delta += h_next.T @ d_cur_state
        gw_std += h_next.T @ d_raw_std
        dh = dh_next + d_cur_state @ model.w_delta.T + d_raw_std @ model.w_std.T
        dz = dh * (h_tilde - h_prev)
        dh_tilde = dh * z
        dh_prev_gate = dh * (1.0 - z)
        d_concat_z = dz * z * (1.0 - z)
        d_concat_h = dh_tilde * (1.0 - h_tilde ** 2)
        gw_z += concat.T @ d_concat_z
        gw_h += concat.T @ d_concat_h
        d_concat = d_concat_z @ model.w_z.T + d_concat_h @ model.w_h.T
        dh_next = dh_prev_gate + d_concat[:, -model.hidden_dim :]

    gw_enc = obs_last.T @ (dh_next * (1.0 - hidden0 ** 2))
    return loss, {
        "w_enc": gw_enc.astype(np.float32),
        "w_z": gw_z.astype(np.float32),
        "w_h": gw_h.astype(np.float32),
        "w_delta": gw_delta.astype(np.float32),
        "w_std": gw_std.astype(np.float32),
    }


def train_dynamics_model(
    model: MLPDynamicsPredictor | GRUDynamicsPredictor,
    *,
    train_input: WorldModelInput,
    train_targets: np.ndarray,
    val_input: WorldModelInput,
    val_targets: np.ndarray,
    cfg: DynamicsTrainingConfig,
    checkpoint_dir: Path,
    resume_from: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train MLP or GRU dynamics model with train-only norm, cosine LR, early stopping, and checkpoints."""
    t_start = time.monotonic()
    rng = np.random.default_rng(cfg.random_seed)

    normalizer = TrainOnlyNormalizer().fit(train_input, train_targets)
    tr_in_norm = normalizer.transform_input(train_input)
    tr_tgt_norm = normalizer.transform_targets(train_targets)
    va_in_norm = normalizer.transform_input(val_input)
    va_tgt_norm = normalizer.transform_targets(val_targets)

    params = _mlp_params(model) if isinstance(model, MLPDynamicsPredictor) else _gru_params(model)
    m_buf: Dict[str, np.ndarray] = {}
    v_buf: Dict[str, np.ndarray] = {}
    history: List[Dict[str, float]] = []
    start_epoch = 0
    best_val_loss = float("inf")
    no_improve = 0
    best_ckpt_path = checkpoint_dir / "best.npz"
    last_ckpt_path = checkpoint_dir / "last.npz"

    if resume_from is not None:
        meta = load_dynamics_checkpoint(resume_from, model)
        start_epoch = int(meta["epoch"]) + 1
        best_val_loss = float(meta["best_val_loss"])
        history = list(meta.get("history", []))
        prior_best = resume_from.parent / "best.npz"
        if prior_best.exists() and not best_ckpt_path.exists():
            best_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            best_ckpt_path.write_bytes(prior_best.read_bytes())

    n_train = tr_in_norm.obs_history.shape[0]
    step_idx = max(1, start_epoch * max(1, math.ceil(n_train / cfg.batch_size)))

    for epoch in range(start_epoch, cfg.epochs):
        cos_frac = 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, cfg.epochs)))
        lr = cfg.min_learning_rate + (cfg.learning_rate - cfg.min_learning_rate) * cos_frac

        perm = rng.permutation(n_train)
        epoch_losses: List[float] = []
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            sub_in = WorldModelInput(
                obs_history=tr_in_norm.obs_history[idx],
                actions=tr_in_norm.actions[idx],
                context=tr_in_norm.context[idx] if tr_in_norm.context is not None else None,
            )
            sub_tgt = tr_tgt_norm[idx]
            if isinstance(model, MLPDynamicsPredictor):
                loss, grads = _mlp_forward_and_grads(model, sub_in, sub_tgt)
            else:
                loss, grads = _gru_forward_and_grads(model, sub_in, sub_tgt)
            grads = _clip_grads(grads, cfg.grad_clip_norm)
            _adamw_step(params, grads, m_buf, v_buf, step_idx, lr, cfg.weight_decay)
            step_idx += 1
            epoch_losses.append(loss)

        val_pred = model.predict(va_in_norm)
        val_loss, _, _ = _gaussian_nll_and_grad(
            val_pred.predicted_states, val_pred.state_uncertainty_std, va_tgt_norm
        )
        train_loss = float(np.mean(epoch_losses))
        history.append({"epoch": float(epoch), "lr": lr, "train_nll": train_loss, "val_nll": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            best_sha = save_dynamics_checkpoint(
                best_ckpt_path,
                model_name=cfg.model_name,
                params=params,
                normalizer=normalizer,
                epoch=epoch,
                best_val_loss=best_val_loss,
                history=history,
            )
        else:
            no_improve += 1

        last_sha = save_dynamics_checkpoint(
            last_ckpt_path,
            model_name=cfg.model_name,
            params=params,
            normalizer=normalizer,
            epoch=epoch,
            best_val_loss=best_val_loss,
            history=history,
        )
        if no_improve >= cfg.early_stopping_patience:
            break

    if best_ckpt_path.exists():
        load_dynamics_checkpoint(best_ckpt_path, model)
    else:
        save_dynamics_checkpoint(
            best_ckpt_path,
            model_name=cfg.model_name,
            params=params,
            normalizer=normalizer,
            epoch=max(0, len(history) - 1),
            best_val_loss=best_val_loss,
            history=history,
        )
    if not last_ckpt_path.exists():
        last_sha = save_dynamics_checkpoint(
            last_ckpt_path,
            model_name=cfg.model_name,
            params=params,
            normalizer=normalizer,
            epoch=max(0, len(history) - 1),
            best_val_loss=best_val_loss,
            history=history,
        )

    return {
        "experiment_id": cfg.experiment_id,
        "model_name": cfg.model_name,
        "best_val_loss": best_val_loss,
        "epochs_completed": len(history),
        "duration_seconds": round(time.monotonic() - t_start, 4),
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "best_checkpoint_sha256": hashlib.sha256(best_ckpt_path.read_bytes()).hexdigest(),
        "last_checkpoint_sha256": last_sha,
        "normalizer": normalizer,
        "history": history,
    }


def evaluate_model_with_normalizer(
    model: WorldModelProtocol,
    *,
    test_input: WorldModelInput,
    test_targets: np.ndarray,
    normalizer: Optional[TrainOnlyNormalizer] = None,
) -> Dict[str, Any]:
    """Evaluate any WorldModelProtocol candidate on the held-out test split."""
    if normalizer is not None:
        pred_norm = model.predict(normalizer.transform_input(test_input))
        pred = normalizer.inverse_transform_prediction(pred_norm)
    else:
        pred = model.predict(test_input)
    return evaluate_world_model_predictions(pred, test_targets)


class HCTT256Exp01Adapter:
    """Adapts Experiment 01 (q, dq, ee, obj) states into HCTT-256's 15D peg_in_hole contract.

    Documents information lost: wrench_6d [9:15] is unavailable (zero-masked with
    explicit availability='NOT_IMPLEMENTED'), and 7-DoF joint kinematics are projected
    to 9D peg-tip pose/velocity in nominal hole frame.
    """

    def convert_step_to_15d(
        self,
        *,
        obj_pos_m: np.ndarray,
        obj_lin_vel_m_s: np.ndarray,
        obj_rpy_deg: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        vec = np.zeros((15,), dtype=np.float32)
        vec[0:3] = (np.asarray(obj_pos_m, dtype=np.float32) * 1000.0)
        vec[3:6] = (np.asarray(obj_lin_vel_m_s, dtype=np.float32) * 1000.0)
        vec[6:9] = np.asarray(obj_rpy_deg, dtype=np.float32)
        provenance = {
            "schema_version": EXP01_SCHEMA_VERSION,
            "wrench_6d_status": "NOT_IMPLEMENTED_ZERO_MASKED",
            "information_lost": ["joint_positions_rad", "joint_velocities_rad_s", "wrench_6d"],
        }
        return vec, provenance
