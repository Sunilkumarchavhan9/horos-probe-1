"""HOROS PROBE-1 Reproducible PyTorch Training & Multi-Horizon Evaluation Pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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


@dataclass(frozen=True)
class Probe1TrainingConfig:
    epochs: int = 10
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    seed: int = 3402026


def fit_masked_train_normalizer(train_ds: Probe1WindowDataset, eps: float = 1e-6) -> TrainOnlyNormalizer:
    """Fit TrainOnlyNormalizer strictly on unmasked training channels (never leaks val/test or masked values)."""
    norm = TrainOnlyNormalizer(eps=eps)
    obs = np.asarray(train_ds.inputs.obs_history, dtype=np.float64)
    obs_m = np.asarray(train_ds.obs_feature_mask, dtype=np.float64)
    obs_denom = np.maximum(obs_m.sum(axis=(0, 1)), 1.0)
    obs_mean = (obs * obs_m).sum(axis=(0, 1)) / obs_denom
    obs_var = (((obs - obs_mean) ** 2) * obs_m).sum(axis=(0, 1)) / obs_denom
    norm.obs_mean = obs_mean.astype(np.float32)
    norm.obs_std = np.maximum(np.sqrt(obs_var), eps).astype(np.float32)

    act = np.asarray(train_ds.inputs.actions, dtype=np.float64)
    norm.act_mean = act.mean(axis=(0, 1)).astype(np.float32)
    norm.act_std = np.maximum(act.std(axis=(0, 1)), eps).astype(np.float32)

    tgt = np.asarray(train_ds.target_states, dtype=np.float64)
    tgt_m = np.asarray(train_ds.state_mask, dtype=np.float64)
    tgt_denom = np.maximum(tgt_m.sum(axis=(0, 1)), 1.0)
    tgt_mean = (tgt * tgt_m).sum(axis=(0, 1)) / tgt_denom
    tgt_var = (((tgt - tgt_mean) ** 2) * tgt_m).sum(axis=(0, 1)) / tgt_denom
    norm.state_mean = tgt_mean.astype(np.float32)
    norm.state_std = np.maximum(np.sqrt(tgt_var), eps).astype(np.float32)
    return norm


def _export_normalizer_state(norm: TrainOnlyNormalizer) -> Dict[str, Any]:
    return {
        "eps": norm.eps,
        "obs_mean": norm.obs_mean.tolist() if norm.obs_mean is not None else None,
        "obs_std": norm.obs_std.tolist() if norm.obs_std is not None else None,
        "act_mean": norm.act_mean.tolist() if norm.act_mean is not None else None,
        "act_std": norm.act_std.tolist() if norm.act_std is not None else None,
        "state_mean": norm.state_mean.tolist() if norm.state_mean is not None else None,
        "state_std": norm.state_std.tolist() if norm.state_std is not None else None,
    }


def _restore_normalizer_state(state: Dict[str, Any]) -> TrainOnlyNormalizer:
    norm = TrainOnlyNormalizer(eps=float(state["eps"]))
    norm.obs_mean = np.asarray(state["obs_mean"], dtype=np.float32)
    norm.obs_std = np.asarray(state["obs_std"], dtype=np.float32)
    norm.act_mean = np.asarray(state["act_mean"], dtype=np.float32)
    norm.act_std = np.asarray(state["act_std"], dtype=np.float32)
    norm.state_mean = np.asarray(state["state_mean"], dtype=np.float32)
    norm.state_std = np.asarray(state["state_std"], dtype=np.float32)
    return norm


def _verify_disjoint_splits(train_ds: Probe1WindowDataset, val_ds: Probe1WindowDataset) -> None:
    tr_cfgs = set(train_ds.config_ids)
    va_cfgs = set(val_ds.config_ids)
    if tr_cfgs & va_cfgs:
        raise ValueError(f"Configuration leakage between train and val: {tr_cfgs & va_cfgs}")
    tr_eps = set(train_ds.episode_ids)
    va_eps = set(val_ds.episode_ids)
    if tr_eps & va_eps:
        raise ValueError(f"Episode leakage between train and val: {tr_eps & va_eps}")
    if train_ds.action_representation != val_ds.action_representation:
        raise ValueError(
            f"Action representation mismatch: train={train_ds.action_representation!r} vs val={val_ds.action_representation!r}."
        )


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


def _save_resume_bundle(
    ckpt_path: Path,
    *,
    model: Probe1PyTorchWorldModel,
    optimizer: Any,
    scheduler: Any,
    normalizer: TrainOnlyNormalizer,
    epoch: int,
    best_epoch: int,
    best_val_loss: float,
    rng: np.random.Generator,
    dataset_sha256: str,
) -> str:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_schema_version": model.config.model_version,
        "config": model.config.to_dict(),
        "config_sha256": model.config.config_sha256(),
        "dataset_sha256": dataset_sha256,
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "normalizer_state": _export_normalizer_state(normalizer),
        "normalizer_provenance": "train_split_only",
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": rng.bit_generator.state,
    }
    torch.save(payload, ckpt_path)
    return hashlib.sha256(ckpt_path.read_bytes()).hexdigest()


def train_probe1_world_model(
    model_cfg: Probe1ModelConfig,
    train_cfg: Probe1TrainingConfig,
    train_ds: Probe1WindowDataset,
    val_ds: Probe1WindowDataset,
    *,
    output_dir: Path,
    resume_from: Optional[Path] = None,
    exact_resume: bool = True,
) -> Dict[str, Any]:
    """Train Probe1PyTorchWorldModel with exact resume state, masked normalization, and SHA-256 provenance."""
    if torch is None:
        raise ImportError("PyTorch is required for train_probe1_world_model().")
    _verify_disjoint_splits(train_ds, val_ds)

    torch.manual_seed(train_cfg.seed)
    rng = np.random.default_rng(train_cfg.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = Probe1PyTorchWorldModel(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, train_cfg.epochs))

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    resume_mode = "fresh"

    if resume_from is not None:
        bundle = torch.load(resume_from, map_location="cpu", weights_only=False)
        if exact_resume and "optimizer_state_dict" in bundle and "scheduler_state_dict" in bundle:
            if bundle.get("config_sha256") != model_cfg.config_sha256():
                raise ValueError(
                    f"Exact resume rejected: config_sha256 mismatch "
                    f"{bundle.get('config_sha256')!r} != {model_cfg.config_sha256()!r}."
                )
            if bundle.get("dataset_sha256") != train_ds.dataset_sha256:
                raise ValueError(
                    f"Exact resume rejected: dataset_sha256 mismatch "
                    f"{bundle.get('dataset_sha256')!r} != {train_ds.dataset_sha256!r}."
                )
            model.load_state_dict(bundle["state_dict"])
            optimizer.load_state_dict(bundle["optimizer_state_dict"])
            scheduler.load_state_dict(bundle["scheduler_state_dict"])
            normalizer = _restore_normalizer_state(bundle["normalizer_state"])
            start_epoch = int(bundle["epoch"]) + 1
            best_epoch = int(bundle["best_epoch"])
            best_val_loss = float(bundle["best_val_loss"])
            if "torch_rng_state" in bundle:
                torch.set_rng_state(bundle["torch_rng_state"])
            if "numpy_rng_state" in bundle:
                rng.bit_generator.state = bundle["numpy_rng_state"]
            resume_mode = "exact_resume"
        else:
            model.load_state_dict(bundle["state_dict"])
            normalizer = fit_masked_train_normalizer(train_ds)
            resume_mode = "warm_start"
    else:
        normalizer = fit_masked_train_normalizer(train_ds)

    history: List[Dict[str, float]] = []
    best_ckpt = output_dir / "best.pt"
    last_ckpt = output_dir / "last.pt"

    for epoch in range(start_epoch, train_cfg.epochs + 1):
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
            _save_resume_bundle(
                best_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                normalizer=normalizer,
                epoch=epoch,
                best_epoch=best_epoch,
                best_val_loss=best_val_loss,
                rng=rng,
                dataset_sha256=train_ds.dataset_sha256,
            )

        last_sha = _save_resume_bundle(
            last_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            normalizer=normalizer,
            epoch=epoch,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            rng=rng,
            dataset_sha256=train_ds.dataset_sha256,
        )

    if not best_ckpt.exists():
        _save_resume_bundle(
            best_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            normalizer=normalizer,
            epoch=max(start_epoch - 1, train_cfg.epochs),
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            rng=rng,
            dataset_sha256=train_ds.dataset_sha256,
        )
    if not last_ckpt.exists():
        last_sha = _save_resume_bundle(
            last_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            normalizer=normalizer,
            epoch=max(start_epoch - 1, train_cfg.epochs),
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            rng=rng,
            dataset_sha256=train_ds.dataset_sha256,
        )

    best_sha = hashlib.sha256(best_ckpt.read_bytes()).hexdigest()
    manifest = {
        "resume_mode": resume_mode,
        "model_config": model_cfg.to_dict(),
        "config_sha256": model_cfg.config_sha256(),
        "dataset_sha256": train_ds.dataset_sha256,
        "training_config": asdict(train_cfg),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_checkpoint_sha256": best_sha,
        "last_checkpoint_sha256": last_sha,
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
