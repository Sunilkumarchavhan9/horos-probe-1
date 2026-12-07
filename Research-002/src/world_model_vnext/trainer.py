"""Reproducible, governance-gated training orchestrator for HCTT-256 (HOROS World Model vNext).

Preserves the authoritative Stage 3.4 / P64 governance barrier:
    TRAINING_PERMITTED = 0
    EXECUTION_AUTHORIZED = 0

Provides:
- Pinned training configuration (`HCTTTrainingConfig`) with deterministic seeds,
  AdamW + warmup + CosineAnnealingLR hyperparameters, and dataset split fingerprints.
- Deterministic multi-task interleaved batching across `compliant_prelift` and
  `peg_in_hole` without leaking privileged audit targets into model inputs.
- Full checkpoint save/resume (model, optimizer, scheduler, epoch, step, RNG,
  and split fingerprints).
- Read-only `preflight_verify()` mode (zero gradient updates) and fail-closed
  `train()` gated on explicit human authorization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .contracts import (
    ContractViolationError,
    HCTTArchitectureConfig,
    LOCKED_HCTT_CONFIG,
)
from .dataset import HCTTTemporalDataset, split_batch_inputs_and_targets
from .evaluator import HCTTReadOnlyEvaluator
from .hctt import HCTTWorldModel
from .losses import HCTTMultiObjectiveLoss
from .runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED, TrainingAuthorizationError
from .target_loader import AuditTargetLoader


EXPECTED_STAGE3_SPLIT_SHA256: Dict[str, str] = {
    "train": "9c834469db58b35a00e7ecfbe1de47f01c2fb8208d3df4619ae110e735eb0a05",
    "val": "abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e",
    "calib": "5d4978fe3565dccb61aaccbe1f620af0f398c9658576fe32d939f50f0f3528ed",
}


def compute_split_sha256(sample_ids: Sequence[str]) -> str:
    payload = json.dumps(sorted(str(s) for s in sample_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_pref: str = "auto") -> torch.device:
    pref = str(device_pref).lower().strip()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref in ("cpu", "cuda"):
        if pref == "cuda" and not torch.cuda.is_available():
            raise ContractViolationError("Requested device='cuda' but CUDA is not available.")
        return torch.device(pref)
    raise ContractViolationError(f"Unsupported device '{device_pref}'. Use 'auto', 'cpu', or 'cuda'.")


@dataclass(frozen=True)
class HCTTTrainingConfig:
    """Pinned training configuration for HCTT-256 first world model experiment."""

    experiment_id: str = "hctt256_stage3_first_training_v1"
    production_root: str = "Research-002/experiments/stage3_production"
    split_manifest_path: str = "Research-002/experiments/stage3_production/stage34_episode_split_manifest.json"
    output_dir: str = "Research-002/experiments/hctt256_first_training/runs/v1"
    checkpoint_dir: str = "Research-002/experiments/hctt256_first_training/checkpoints/v1"
    seed: int = 3402026
    epochs: int = 40
    batch_size: int = 32
    learning_rate: float = 3e-4
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-2
    warmup_epochs: int = 3
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 8
    device: str = "auto"
    expected_train_split_sha256: str = EXPECTED_STAGE3_SPLIT_SHA256["train"]
    expected_val_split_sha256: str = EXPECTED_STAGE3_SPLIT_SHA256["val"]
    expected_calib_split_sha256: str = EXPECTED_STAGE3_SPLIT_SHA256["calib"]

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ContractViolationError("epochs and batch_size must be >= 1")
        if self.learning_rate <= 0.0 or self.min_learning_rate < 0.0:
            raise ContractViolationError("learning_rate must be > 0 and min_learning_rate >= 0")
        if self.warmup_epochs < 0 or self.warmup_epochs >= self.epochs:
            raise ContractViolationError("warmup_epochs must satisfy 0 <= warmup_epochs < epochs")
        if self.grad_clip_norm <= 0.0:
            raise ContractViolationError("grad_clip_norm must be > 0")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: Path | str) -> "HCTTTrainingConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        # Ignore governance/metadata keys if present in wrapper manifest
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


def interleave_task_batches(
    dataset: HCTTTemporalDataset,
    batch_size: int,
    seed: int,
    shuffle: bool = True,
) -> List[Dict[str, Any]]:
    """Builds deterministically interleaved homogeneous-task batches for balanced multi-task steps."""
    prelift = dataset.iter_homogeneous_batches(
        batch_size=batch_size, task="compliant_prelift", shuffle=shuffle, seed=seed
    )
    pih = dataset.iter_homogeneous_batches(
        batch_size=batch_size, task="peg_in_hole", shuffle=shuffle, seed=seed + 1
    )
    combined: List[Dict[str, Any]] = []
    max_len = max(len(prelift), len(pih))
    for i in range(max_len):
        if i < len(prelift):
            combined.append(prelift[i])
        if i < len(pih):
            combined.append(pih[i])
    return combined


def _move_dict_tensors(payload: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in payload.items()
    }


class HCTTExperimentTrainer:
    """Governance-gated training and checkpoint orchestrator for HCTT-256."""

    def __init__(
        self,
        train_config: Optional[HCTTTrainingConfig] = None,
        arch_config: Optional[HCTTArchitectureConfig] = None,
        repo_root: Optional[Path | str] = None,
    ) -> None:
        self.train_config = train_config or HCTTTrainingConfig()
        self.arch_config = arch_config or LOCKED_HCTT_CONFIG
        self.repo_root = Path(repo_root) if repo_root is not None else Path.cwd()
        self.device = resolve_device(self.train_config.device)

        set_deterministic_seed(self.train_config.seed)
        self.model = HCTTWorldModel(self.arch_config).to(self.device)
        self.loss_fn = HCTTMultiObjectiveLoss(self.arch_config).to(self.device)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.train_config.learning_rate,
            weight_decay=self.train_config.weight_decay,
        )
        warmup = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=max(1, self.train_config.warmup_epochs),
        )
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, self.train_config.epochs - self.train_config.warmup_epochs),
            eta_min=self.train_config.min_learning_rate,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[max(1, self.train_config.warmup_epochs)],
        )

        self.start_epoch: int = 0
        self.global_step: int = 0
        self.best_val_loss: float = float("inf")

    def _resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.repo_root / p)

    @staticmethod
    def assert_training_authorized() -> None:
        if TRAINING_PERMITTED != 1 or EXECUTION_AUTHORIZED != 1:
            raise TrainingAuthorizationError(
                f"Training blocked by governance barrier: TRAINING_PERMITTED={TRAINING_PERMITTED}, "
                f"EXECUTION_AUTHORIZED={EXECUTION_AUTHORIZED}. "
                "Human authorization is required before executing gradient updates."
            )

    def load_verified_datasets(self) -> Tuple[HCTTTemporalDataset, HCTTTemporalDataset, AuditTargetLoader, Dict[str, str]]:
        prod_root = self._resolve_path(self.train_config.production_root)
        manifest_path = self._resolve_path(self.train_config.split_manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        splits = manifest["splits"]

        train_ids = splits["train"]["sample_ids"]
        val_ids = splits["val"]["sample_ids"]
        calib_ids = splits["calib"]["sample_ids"]

        train_sha = compute_split_sha256(train_ids)
        val_sha = compute_split_sha256(val_ids)
        calib_sha = compute_split_sha256(calib_ids)

        if train_sha != self.train_config.expected_train_split_sha256:
            raise ContractViolationError(f"Train split SHA-256 mismatch: {train_sha} != {self.train_config.expected_train_split_sha256}")
        if val_sha != self.train_config.expected_val_split_sha256:
            raise ContractViolationError(f"Val split SHA-256 mismatch: {val_sha} != {self.train_config.expected_val_split_sha256}")
        if calib_sha != self.train_config.expected_calib_split_sha256:
            raise ContractViolationError(f"Calib split SHA-256 mismatch: {calib_sha} != {self.train_config.expected_calib_split_sha256}")

        if set(train_ids) & set(val_ids):
            raise ContractViolationError("Train/val sample_id overlap detected!")

        train_ds = HCTTTemporalDataset(prod_root / "training", allowed_sample_ids=train_ids)
        val_ds = HCTTTemporalDataset(prod_root / "training", allowed_sample_ids=val_ids)
        audit_loader = AuditTargetLoader(prod_root)

        fingerprints = {
            "train_split_sha256": train_sha,
            "val_split_sha256": val_sha,
            "calib_split_sha256": calib_sha,
            "accepted_manifest_sha256": str(manifest.get("accepted_manifest_sha256", "")),
            "audit_manifest_sha256": str(manifest.get("audit_manifest_sha256", "")),
        }
        return train_ds, val_ds, audit_loader, fingerprints

    def preflight_verify(self) -> Dict[str, Any]:
        """Runs read-only dataset, fingerprint, and single-batch no-grad forward/loss verification."""
        train_ds, val_ds, audit_loader, fingerprints = self.load_verified_datasets()
        self.model.eval()

        batch_summaries: Dict[str, Dict[str, Any]] = {}
        with torch.no_grad():
            for task in ("compliant_prelift", "peg_in_hole"):
                batches = train_ds.iter_homogeneous_batches(batch_size=min(16, self.train_config.batch_size), task=task, shuffle=False)
                b = batches[0]
                mi, st = split_batch_inputs_and_targets(b)
                at = audit_loader.get_batch_targets(b["sample_ids"], b["anchor_steps"], st["future_mask"], horizon=self.arch_config.max_future_horizon)
                mi_dev = _move_dict_tensors(mi, self.device)
                st_dev = _move_dict_tensors(st, self.device)
                at_dev = _move_dict_tensors(at, self.device)
                out = self.model(**mi_dev)
                losses = self.loss_fn(out, st_dev, at_dev)
                batch_summaries[task] = {
                    "loss_total": float(losses["loss_total"].item()),
                    "l_sim_dynamics": float(losses["l_sim_dynamics"].item()),
                    "l_mode_focal": float(losses["l_mode_focal"].item()),
                    "l_sys_id": float(losses["l_sys_id"].item()),
                    "l_distill": float(losses["l_distill"].item()),
                }

        return {
            "preflight_ok": True,
            "training_permitted": TRAINING_PERMITTED,
            "execution_authorized": EXECUTION_AUTHORIZED,
            "device": str(self.device),
            "parameter_summary": self.model.parameter_summary(),
            "train_episodes": len(train_ds.episodes),
            "train_windows": len(train_ds.windows),
            "val_episodes": len(val_ds.episodes),
            "val_windows": len(val_ds.windows),
            "fingerprints": fingerprints,
            "sample_no_grad_losses": batch_summaries,
        }

    def save_checkpoint(self, path: Path | str, *, epoch: int, fingerprints: Dict[str, str], val_loss: float) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch_config": asdict(self.arch_config),
            "train_config": self.train_config.to_dict(),
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "best_val_loss": float(self.best_val_loss),
            "val_loss": float(val_loss),
            "fingerprints": dict(fingerprints),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
            },
        }
        torch.save(payload, out_path)
        return out_path

    def load_checkpoint(self, path: Path | str) -> Dict[str, Any]:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.scheduler.load_state_dict(payload["scheduler_state_dict"])
        self.start_epoch = int(payload["epoch"])
        self.global_step = int(payload["global_step"])
        self.best_val_loss = float(payload["best_val_loss"])
        if "rng_state" in payload:
            random.setstate(payload["rng_state"]["python"])
            np.random.set_state(payload["rng_state"]["numpy"])
            torch.set_rng_state(payload["rng_state"]["torch_cpu"])
        return payload

    def train(self, resume_from: Optional[Path | str] = None) -> Dict[str, Any]:
        """Executes HCTT-256 training ONLY when human authorization is granted."""
        self.assert_training_authorized()
        train_ds, val_ds, audit_loader, fingerprints = self.load_verified_datasets()
        if resume_from is not None:
            self.load_checkpoint(resume_from)

        ckpt_dir = self._resolve_path(self.train_config.checkpoint_dir)
        out_dir = self._resolve_path(self.train_config.output_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        history: List[Dict[str, Any]] = []
        epochs_no_improve = 0

        for epoch in range(self.start_epoch, self.train_config.epochs):
            self.model.train()
            train_batches = interleave_task_batches(
                train_ds, batch_size=self.train_config.batch_size, seed=self.train_config.seed + epoch, shuffle=True
            )
            train_loss_sum = 0.0
            for batch in train_batches:
                mi, st = split_batch_inputs_and_targets(batch)
                at = audit_loader.get_batch_targets(
                    batch["sample_ids"], batch["anchor_steps"], st["future_mask"], horizon=self.arch_config.max_future_horizon
                )
                self.optimizer.zero_grad(set_to_none=True)
                outputs = self.model(**_move_dict_tensors(mi, self.device))
                losses = self.loss_fn(outputs, _move_dict_tensors(st, self.device), _move_dict_tensors(at, self.device))
                loss_total = losses["loss_total"]
                if not torch.isfinite(loss_total):
                    raise ContractViolationError(f"Non-finite training loss at epoch={epoch}, step={self.global_step}")
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_config.grad_clip_norm)
                self.optimizer.step()
                self.global_step += 1
                train_loss_sum += float(loss_total.item())

            self.scheduler.step()
            train_loss_avg = train_loss_sum / max(1, len(train_batches))

            # Validation pass
            self.model.eval()
            val_batches = interleave_task_batches(
                val_ds, batch_size=self.train_config.batch_size, seed=self.train_config.seed, shuffle=False
            )
            val_loss_sum = 0.0
            with torch.no_grad():
                for batch in val_batches:
                    mi, st = split_batch_inputs_and_targets(batch)
                    at = audit_loader.get_batch_targets(
                        batch["sample_ids"], batch["anchor_steps"], st["future_mask"], horizon=self.arch_config.max_future_horizon
                    )
                    outputs = self.model(**_move_dict_tensors(mi, self.device))
                    losses = self.loss_fn(outputs, _move_dict_tensors(st, self.device), _move_dict_tensors(at, self.device))
                    val_loss_sum += float(losses["loss_total"].item())
            val_loss_avg = val_loss_sum / max(1, len(val_batches))

            history.append(
                {
                    "epoch": epoch + 1,
                    "lr": float(self.optimizer.param_groups[0]["lr"]),
                    "train_loss": train_loss_avg,
                    "val_loss": val_loss_avg,
                }
            )
            self.save_checkpoint(ckpt_dir / "last.pt", epoch=epoch + 1, fingerprints=fingerprints, val_loss=val_loss_avg)
            if val_loss_avg < self.best_val_loss:
                self.best_val_loss = val_loss_avg
                epochs_no_improve = 0
                self.save_checkpoint(ckpt_dir / "best.pt", epoch=epoch + 1, fingerprints=fingerprints, val_loss=val_loss_avg)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.train_config.early_stopping_patience:
                    break

        # Post-training read-only validation evaluation
        evaluator = HCTTReadOnlyEvaluator(audit_loader)
        val_eval = evaluator.evaluate_hctt(self.model, val_ds, batch_size=self.train_config.batch_size)
        report = {
            "experiment_id": self.train_config.experiment_id,
            "fingerprints": fingerprints,
            "best_val_loss": self.best_val_loss,
            "history": history,
            "val_evaluation": val_eval,
        }
        (out_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
