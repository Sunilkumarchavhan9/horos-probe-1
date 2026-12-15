"""HOROS PROBE-1 Reproducible PyTorch Training & Multi-Horizon Evaluation Pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - lightweight CPU CI without torch
    torch = None  # type: ignore[assignment]

from probe1_3d.dynamics_trainer import TrainOnlyNormalizer
from probe1_3d.probe1_data_adapter import (
    STATE_SLICES_37D,
    Probe1WindowDataset,
    normalize_quat_wxyz,
)
from probe1_3d.probe1_pytorch_world_model import Probe1ModelConfig, Probe1PyTorchWorldModel
from probe1_3d.world_model_interface import PersistenceZeroDeltaBaseline, WorldModelInput


@dataclass(frozen=True)
class Probe1TrainingConfig:
    epochs: int = 10
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    seed: int = 3402026


def _verify_disjoint_splits(train_ds: Probe1WindowDataset, val_ds: Probe1WindowDataset, test_ds: Optional[Probe1WindowDataset]) -> None:
    tr_cfgs = set(train_ds.config_ids)
    va_cfgs = set(val_ds.config_ids)
    if tr_cfgs & va_cfgs:
        raise ValueError(f"Configuration leakage between train and val: {tr_cfgs & va_cfgs}")
    if test_ds is not None:
        te_cfgs = set(test_ds.config_ids)
        if (tr_cfgs & te_cfgs) or (va_cfgs & te_cfgs):
            raise ValueError("Configuration leakage involving test split.")


def _iter_batches(ds: Probe1WindowDataset, normalizer: TrainOnlyNormalizer, batch_size: int, shuffle: bool, rng: np.random.Generator):
    norm_in = normalizer.transform_input(ds.inputs)
    norm_tgt = normalizer.transform_targets(ds.target_states)
    n = norm_in.obs_history.shape[0]
    order = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield {
            "obs": torch.as_tensor(norm_in.obs_history[idx], dtype=torch.float32),
            "act": torch.as_tensor(norm_in.actions[idx], dtype=torch.float32),
            "ctx": torch.as_tensor(norm_in.context[idx], dtype=torch.float32) if norm_in.context is not None else None,
            "tgt_states": torch.as_tensor(norm_tgt[idx], dtype=torch.float32),
            "tgt_modes": torch.as_tensor(ds.target_modes[idx], dtype=torch.long),
            "tgt_failures": torch.as_tensor(ds.target_failures[idx], dtype=torch.float32),
            "state_mask": torch.as_tensor(ds.state_mask[idx], dtype=torch.float32),
            "mode_mask": torch.as_tensor(ds.mode_mask[idx], dtype=torch.float32),
            "failure_mask": torch.as_tensor(ds.failure_mask[idx], dtype=torch.float32),
        }


def train_probe1_world_model(
    model_cfg: Probe1ModelConfig,
    train_cfg: Probe1TrainingConfig,
    train_ds: Probe1WindowDataset,
    val_ds: Probe1WindowDataset,
    *,
    output_dir: Path,
    resume_from: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train Probe1PyTorchWorldModel with train-only normalization, masked losses, and SHA-256 provenance."""
    if torch is None:
        raise ImportError("PyTorch is required for train_probe1_world_model().")
    _verify_disjoint_splits(train_ds, val_ds, None)

    torch.manual_seed(train_cfg.seed)
    rng = np.random.default_rng(train_cfg.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    normalizer = TrainOnlyNormalizer().fit(train_ds.inputs, train_ds.target_states)
    model = Probe1PyTorchWorldModel.load_checkpoint(resume_from) if resume_from is not None else Probe1PyTorchWorldModel(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, train_cfg.epochs))

    best_val_loss = float("inf")
    best_epoch = 0
    history: List[Dict[str, float]] = []
    best_ckpt = output_dir / "best.pt"
    last_ckpt = output_dir / "last.pt"

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        tr_losses: List[float] = []
        for batch in _iter_batches(train_ds, normalizer, train_cfg.batch_size, True, rng):
            optimizer.zero_grad()
            out = model(batch["obs"], batch["act"], batch["ctx"])
            losses = model.compute_loss(
                out,
                batch["tgt_states"],
                batch["tgt_modes"],
                batch["tgt_failures"],
                state_mask=batch["state_mask"],
                mode_mask=batch["mode_mask"],
                failure_mask=batch["failure_mask"],
            )
            losses["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
            optimizer.step()
            tr_losses.append(float(losses["total_loss"].item()))
        scheduler.step()

        model.eval()
        val_losses: List[float] = []
        with torch.no_grad():
            for batch in _iter_batches(val_ds, normalizer, train_cfg.batch_size, False, rng):
                out = model(batch["obs"], batch["act"], batch["ctx"])
                losses = model.compute_loss(
                    out,
                    batch["tgt_states"],
                    batch["tgt_modes"],
                    batch["tgt_failures"],
                    state_mask=batch["state_mask"],
                    mode_mask=batch["mode_mask"],
                    failure_mask=batch["failure_mask"],
                )
                val_losses.append(float(losses["total_loss"].item()))

        tr_mean = float(np.mean(tr_losses))
        va_mean = float(np.mean(val_losses))
        history.append({"epoch": float(epoch), "train_loss": tr_mean, "val_loss": va_mean})
        if va_mean < best_val_loss:
            best_val_loss = va_mean
            best_epoch = epoch
            model.save_checkpoint(best_ckpt)

    last_manifest = model.save_checkpoint(last_ckpt)
    best_sha = hashlib.sha256(best_ckpt.read_bytes()).hexdigest()
    manifest = {
        "model_config": model_cfg.to_dict(),
        "training_config": asdict(train_cfg),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_checkpoint_sha256": best_sha,
        "last_checkpoint_sha256": last_manifest["checkpoint_sha256"],
        "history": history,
        "normalization_provenance": "train_split_only",
    }
    (output_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"model": model, "normalizer": normalizer, "manifest": manifest, "best_ckpt": best_ckpt, "last_ckpt": last_ckpt}


def _quat_geodesic_error_rad(q_pred: np.ndarray, q_true: np.ndarray) -> float:
    qp = normalize_quat_wxyz(q_pred)
    qt = normalize_quat_wxyz(q_true)
    dots = np.clip(np.abs(np.sum(qp * qt, axis=-1)), 0.0, 1.0)
    return float(np.mean(2.0 * np.arccos(dots)))


def evaluate_probe1_prediction(
    pred_states: np.ndarray,
    pred_std: np.ndarray,
    target_states: np.ndarray,
    *,
    horizons: Sequence[int] = (1, 3, 5, 10, 20),
) -> Dict[str, Any]:
    """Evaluate state MSE/RMSE, position L2, quaternion geodesic error, and uncertainty NLL across horizons."""
    max_h = target_states.shape[1]
    horizon_metrics: Dict[str, Dict[str, float]] = {}
    for h in horizons:
        if h > max_h:
            continue
        p = pred_states[:, :h, :]
        s = np.maximum(pred_std[:, :h, :], 1e-6)
        t = target_states[:, :h, :]
        mse = float(np.mean((p - t) ** 2))
        rmse = float(np.sqrt(mse))
        nll = float(0.5 * np.mean(np.log(s * s) + ((t - p) ** 2) / (s * s)))
        ee_err_m = float(np.mean(np.linalg.norm(p[:, :, STATE_SLICES_37D["ee_pos_m"]] - t[:, :, STATE_SLICES_37D["ee_pos_m"]], axis=-1)))
        obj_err_m = float(np.mean(np.linalg.norm(p[:, :, STATE_SLICES_37D["obj_pos_m"]] - t[:, :, STATE_SLICES_37D["obj_pos_m"]], axis=-1)))
        ee_rot_rad = _quat_geodesic_error_rad(p[:, :, STATE_SLICES_37D["ee_quat_wxyz"]], t[:, :, STATE_SLICES_37D["ee_quat_wxyz"]])
        obj_rot_rad = _quat_geodesic_error_rad(p[:, :, STATE_SLICES_37D["obj_quat_wxyz"]], t[:, :, STATE_SLICES_37D["obj_quat_wxyz"]])
        horizon_metrics[f"H={h}"] = {
            "state_mse": mse,
            "state_rmse": rmse,
            "gaussian_nll": nll,
            "ee_pos_err_m": ee_err_m,
            "obj_pos_err_m": obj_err_m,
            "ee_rot_err_rad": ee_rot_rad,
            "obj_rot_err_rad": obj_rot_rad,
        }
    return {"horizons": horizon_metrics}
