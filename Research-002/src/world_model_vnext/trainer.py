"""Reproducible, governance-gated training orchestrator for HCTT-256 (HOROS World Model vNext).

Preserves the authoritative Stage 3.4 / P64 governance barrier:
    TRAINING_PERMITTED = 0
    EXECUTION_AUTHORIZED = 0

Provides:
- Pinned training configuration (`HCTTTrainingConfig`) with deterministic seeds,
  AdamW + warmup + CosineAnnealingLR hyperparameters, and dataset split fingerprints.
- Strict allowlisted data and privileged-target loading (train + val ONLY;
  calibration and test files are never opened).
- Deterministic multi-task interleaved batching across `compliant_prelift` and
  `peg_in_hole`.
- Full checkpoint save/resume with split + config SHA-256 verification and
  Python/NumPy/Torch CPU/CUDA RNG state restoration.
- Best-checkpoint restoration prior to final validation evaluation (`best.pt`
  evaluated while `last.pt` is preserved for recovery).
- Validation-only B1-B4 baseline comparison with explicit compatibility reporting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import socket
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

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
from .losses_v2 import (
    HCTTMultiObjectiveLossV2,
    HCTTObjectiveV2Config,
    TrainOnlyNormalizationStats,
    compute_train_only_class_weights,
    compute_train_only_task_stats,
)
from .runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED, TrainingAuthorizationError
from .scoped_training_auth import (
    SCOPED_ENTRY_POINT,
    mark_authorization_consumed,
    verify_scoped_training_authorization,
)
from .scoped_training_auth_v2 import (
    SCOPED_EXP3A_EXPERIMENT_ID,
    SCOPED_EXP3A_NORM_SCHEMA_VERSION,
    SCOPED_EXP3A_OBJECTIVE_VERSION,
    SCOPED_EXP3B_EXPERIMENT_ID,
    SCOPED_V2_AUTHORIZATION_ID,
    SCOPED_V2_NORM_SCHEMA_VERSION,
    SCOPED_V2_OBJECTIVE_VERSION,
    SCOPED_V2_SAMPLER_VERSION,
    compute_v2_integrity_sha256,
    generate_pending_resume_authorization_v2,
    mark_authorization_v2_consumed,
    verify_scoped_resume_authorization_v2,
    verify_scoped_training_authorization_exp3a,
    verify_scoped_training_authorization_exp3b,
    verify_scoped_training_authorization_v2,
)
from .target_loader import AuditTargetLoader


EXPECTED_STAGE3_SPLIT_SHA256: Dict[str, str] = {
    "train": "9c834469db58b35a00e7ecfbe1de47f01c2fb8208d3df4619ae110e735eb0a05",
    "val": "abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e",
    "calib": "5d4978fe3565dccb61aaccbe1f620af0f398c9658576fe32d939f50f0f3528ed",
}


def compute_split_sha256(sample_ids: Sequence[str]) -> str:
    payload = json.dumps(sorted(str(s) for s in sample_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


RESUME_COMPAT_EXCLUDED_FIELDS = ("output_dir", "checkpoint_dir")


def compute_config_sha256(
    train_config: "HCTTTrainingConfig",
    arch_config: HCTTArchitectureConfig,
) -> str:
    payload = {
        "train_config": train_config.to_dict(),
        "arch_config": asdict(arch_config),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def compute_resume_compatibility_sha256(
    train_config: "HCTTTrainingConfig",
    arch_config: HCTTArchitectureConfig,
) -> str:
    """Computes training-semantic compatibility digest excluding only run-location directories."""
    tc_dict = train_config.to_dict()
    for field in RESUME_COMPAT_EXCLUDED_FIELDS:
        tc_dict.pop(field, None)
    payload = {
        "train_config": tc_dict,
        "arch_config": asdict(arch_config),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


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
    objective_version: str = "v1"
    task_sampling_strategy: str = "interleaved"
    objective_v2_config: Optional[Dict[str, Any]] = None
    parent_checkpoint_sha256: Optional[str] = None
    normalization_config: Optional[Dict[str, Any]] = None
    candidate_config_sha256: Optional[str] = None
    initial_learning_rate: Optional[float] = None

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ContractViolationError("epochs and batch_size must be >= 1")
        if self.learning_rate <= 0.0 or self.min_learning_rate < 0.0:
            raise ContractViolationError("learning_rate must be > 0 and min_learning_rate >= 0")
        if self.min_learning_rate > self.learning_rate:
            raise ContractViolationError("min_learning_rate must not exceed learning_rate")
        if self.initial_learning_rate is not None:
            if self.initial_learning_rate <= 0.0 or self.initial_learning_rate > self.learning_rate:
                raise ContractViolationError(
                    "initial_learning_rate must satisfy 0 < initial_learning_rate <= learning_rate"
                )
        if self.warmup_epochs < 0 or self.warmup_epochs >= self.epochs:
            raise ContractViolationError("warmup_epochs must satisfy 0 <= warmup_epochs < epochs")
        if self.grad_clip_norm <= 0.0:
            raise ContractViolationError("grad_clip_norm must be > 0")
        if self.objective_version not in ("v1", "v2"):
            raise ContractViolationError(f"Unsupported objective_version: {self.objective_version!r}")
        if self.task_sampling_strategy not in ("interleaved", "oversample_smaller", "undersample_larger"):
            raise ContractViolationError(f"Unsupported task_sampling_strategy: {self.task_sampling_strategy!r}")
        if self.objective_version == "v2" or self.experiment_id != "hctt256_stage3_first_training_v1":
            for dir_name, dir_val in (("output_dir", self.output_dir), ("checkpoint_dir", self.checkpoint_dir)):
                norm_p = str(dir_val).replace("\\", "/").lower()
                if "hctt256_first_training" in norm_p:
                    raise ContractViolationError(
                        f"Experiment 2 {dir_name} ({dir_val!r}) must be isolated from hctt256_first_training"
                    )

    def to_dict(self) -> Dict[str, Any]:
        base = asdict(self)
        # Preserve exact v1 canonical dictionary & config_sha256 when v1 defaults are used
        if (
            self.objective_version == "v1"
            and self.task_sampling_strategy == "interleaved"
            and self.objective_v2_config is None
            and self.parent_checkpoint_sha256 is None
            and self.normalization_config is None
        ):
            base.pop("objective_version", None)
            base.pop("task_sampling_strategy", None)
            base.pop("objective_v2_config", None)
            base.pop("parent_checkpoint_sha256", None)
            base.pop("normalization_config", None)
        base.pop("candidate_config_sha256", None)
        if self.initial_learning_rate is None:
            base.pop("initial_learning_rate", None)
        return base

    @classmethod
    def from_json(cls, path: Path | str) -> "HCTTTrainingConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ContractViolationError("Config JSON must be an object")

        # Nested Experiment 2 candidate schema detection & strict parsing
        is_nested_v2 = (
            raw.get("objective_version") == "v2"
            or "objective_v2" in raw
            or "training_schedule" in raw
            or "task_sampler" in raw
        )
        if not is_nested_v2:
            valid_fields = set(cls.__dataclass_fields__.keys())
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            return cls(**filtered)

        for req_sec in ("experiment_id", "objective_v2", "task_sampler", "training_schedule", "splits", "normalization"):
            if req_sec not in raw:
                raise ContractViolationError(f"Experiment 2 config missing required section '{req_sec}'")
        for req_dir in ("output_dir", "checkpoint_dir"):
            if req_dir not in raw or not str(raw[req_dir]).strip():
                raise ContractViolationError(f"Experiment 2 config missing required directory '{req_dir}'")

        # Validate nested objective_v2 config strictly
        obj_v2 = HCTTObjectiveV2Config(**raw["objective_v2"])
        if "objective_v2_sha256" in raw and raw["objective_v2_sha256"] != obj_v2.config_sha256:
            raise ContractViolationError("Experiment 2 objective_v2_sha256 mismatch against objective_v2 fields")

        ts_sec = raw["task_sampler"]
        if "task_sampling_strategy" not in ts_sec:
            raise ContractViolationError("Experiment 2 task_sampler missing 'task_sampling_strategy'")

        sched = raw["training_schedule"]
        for req_k in ("seed", "epochs", "batch_size", "learning_rate", "min_learning_rate", "weight_decay", "warmup_epochs", "grad_clip_norm", "early_stopping_patience"):
            if req_k not in sched:
                raise ContractViolationError(f"Experiment 2 training_schedule missing '{req_k}'")

        splits = raw["splits"]
        if "train_split_sha256" not in splits or "val_split_sha256" not in splits:
            raise ContractViolationError("Experiment 2 splits missing train_split_sha256 or val_split_sha256")

        norm_sec = raw["normalization"]
        if norm_sec.get("source_split") != "train":
            raise ContractViolationError("Experiment 2 normalization.source_split must be 'train'")
        if "state_channel_scaling_policy" in norm_sec and norm_sec["state_channel_scaling_policy"] is not None:
            pol = norm_sec["state_channel_scaling_policy"]
            if not isinstance(pol, dict) or pol.get("strategy") != "bounded_relative_group_std":
                raise ContractViolationError(
                    f"Unsupported state_channel_scaling_policy: {pol!r}"
                )
            pg = pol.get("physical_groups")
            if not isinstance(pg, dict) or not all(t in pg for t in ("compliant_prelift", "peg_in_hole")):
                raise ContractViolationError(
                    "state_channel_scaling_policy.physical_groups must define compliant_prelift and peg_in_hole"
                )

        actual_cand_sha = hashlib.sha256(
            json.dumps({k: v for k, v in raw.items() if k != "candidate_config_sha256"}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if "candidate_config_sha256" in raw:
            if raw["candidate_config_sha256"] != actual_cand_sha:
                raise ContractViolationError("Experiment 2 candidate_config_sha256 mismatch against config JSON")

        return cls(
            experiment_id=str(raw["experiment_id"]),
            production_root=str(raw.get("production_root", "Research-002/experiments/stage3_production")),
            split_manifest_path=str(
                raw.get("split_manifest_path", "Research-002/experiments/stage3_production/stage34_episode_split_manifest.json")
            ),
            output_dir=str(raw["output_dir"]),
            checkpoint_dir=str(raw["checkpoint_dir"]),
            seed=int(sched["seed"]),
            epochs=int(sched["epochs"]),
            batch_size=int(sched["batch_size"]),
            learning_rate=float(sched["learning_rate"]),
            min_learning_rate=float(sched["min_learning_rate"]),
            initial_learning_rate=(
                float(sched["initial_learning_rate"])
                if sched.get("initial_learning_rate") is not None
                else None
            ),
            weight_decay=float(sched["weight_decay"]),
            warmup_epochs=int(sched["warmup_epochs"]),
            grad_clip_norm=float(sched["grad_clip_norm"]),
            early_stopping_patience=int(sched["early_stopping_patience"]),
            device=str(raw.get("device", "auto")),
            expected_train_split_sha256=str(splits["train_split_sha256"]),
            expected_val_split_sha256=str(splits["val_split_sha256"]),
            expected_calib_split_sha256=str(splits.get("calib_split_sha256", EXPECTED_STAGE3_SPLIT_SHA256["calib"])),
            objective_version="v2",
            task_sampling_strategy=str(ts_sec["task_sampling_strategy"]),
            objective_v2_config=obj_v2.to_dict(),
            parent_checkpoint_sha256=raw.get("parent_checkpoint_sha256"),
            normalization_config=dict(norm_sec),
            candidate_config_sha256=raw.get("candidate_config_sha256") or actual_cand_sha,
        )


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


TASK_SAMPLER_VERSION = "hctt256_task_balanced_sampler_v1.0"


@dataclass(frozen=True)
class TaskBalancedScheduleSummary:
    sampler_version: str
    strategy: str
    steps_per_task: Dict[str, int]
    total_steps: int
    task_update_ratio: float
    oversampled_task: Optional[str]
    undersampled_task: Optional[str]
    duplicate_batches_added: int


def build_task_balanced_batches(
    dataset: HCTTTemporalDataset,
    *,
    batch_size: int,
    seed: int,
    strategy: str = "oversample_smaller",
    val_sample_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], TaskBalancedScheduleSummary]:
    """Constructs deterministic 1:1 task-balanced batches from train_ds only."""
    if strategy not in ("oversample_smaller", "undersample_larger"):
        raise ContractViolationError(f"Unsupported task-balanced strategy: {strategy!r}")

    if val_sample_ids is not None:
        train_sids = {ep.sample_id for ep in dataset.episodes}
        overlap = train_sids & set(str(s) for s in val_sample_ids)
        if overlap:
            raise ContractViolationError(f"Validation sample_ids leaked into training sampler: {sorted(overlap)[:5]}")

    prelift = dataset.iter_homogeneous_batches(batch_size=batch_size, task="compliant_prelift", shuffle=True, seed=seed)
    pih = dataset.iter_homogeneous_batches(batch_size=batch_size, task="peg_in_hole", shuffle=True, seed=seed + 1)
    if not prelift or not pih:
        raise ContractViolationError("Both 'compliant_prelift' and 'peg_in_hole' must have >= 1 batch for task balancing.")

    rng = random.Random(seed + 101)
    n_p, n_g = len(prelift), len(pih)
    oversampled: Optional[str] = None
    undersampled: Optional[str] = None
    dup_added = 0

    if strategy == "oversample_smaller":
        target = max(n_p, n_g)
        if n_p < target:
            oversampled = "compliant_prelift"
            dup_added = target - n_p
            extra = [prelift[rng.randrange(n_p)] for _ in range(dup_added)]
            prelift = prelift + extra
        elif n_g < target:
            oversampled = "peg_in_hole"
            dup_added = target - n_g
            extra = [pih[rng.randrange(n_g)] for _ in range(dup_added)]
            pih = pih + extra
    else:
        target = min(n_p, n_g)
        if n_p > target:
            undersampled = "compliant_prelift"
            prelift = prelift[:target]
        elif n_g > target:
            undersampled = "peg_in_hole"
            pih = pih[:target]

    combined: List[Dict[str, Any]] = []
    for b_p, b_g in zip(prelift, pih):
        combined.append(b_p)
        combined.append(b_g)

    summary = TaskBalancedScheduleSummary(
        sampler_version=TASK_SAMPLER_VERSION,
        strategy=strategy,
        steps_per_task={"compliant_prelift": len(prelift), "peg_in_hole": len(pih)},
        total_steps=len(combined),
        task_update_ratio=float(len(prelift)) / float(len(pih)),
        oversampled_task=oversampled,
        undersampled_task=undersampled,
        duplicate_batches_added=dup_added,
    )
    return combined, summary


def compute_train_only_normalization_bundle(
    *,
    train_ds: HCTTTemporalDataset,
    audit_loader: AuditTargetLoader,
    expected_train_split_sha256: str,
    objective_cfg: HCTTObjectiveV2Config,
    val_sample_ids: Optional[Sequence[str]] = None,
    normalization_config: Optional[Dict[str, Any]] = None,
) -> Tuple[TrainOnlyNormalizationStats, torch.Tensor]:
    """Derives train-only channel statistics and class weights bound to train_split_sha256."""
    if not train_ds.episodes:
        raise ContractViolationError("Cannot compute normalization bundle from empty train_ds.")
    train_sids = [ep.sample_id for ep in train_ds.episodes]
    if val_sample_ids is not None and (set(train_sids) & set(str(s) for s in val_sample_ids)):
        raise ContractViolationError("Validation sample_ids detected inside train_ds.")
    actual_sha = compute_split_sha256(train_sids)
    if actual_sha != expected_train_split_sha256:
        raise ContractViolationError(
            f"train_ds split SHA-256 ({actual_sha}) != expected ({expected_train_split_sha256})."
        )

    by_task: Dict[str, Any] = {}
    mode_counts = np.zeros(objective_cfg.num_operational_modes, dtype=np.int64)
    for task_name in ("compliant_prelift", "peg_in_hole"):
        eps = [ep for ep in train_ds.episodes if ep.task == task_name]
        if not eps:
            raise ContractViolationError(f"train_ds missing episodes for required task '{task_name}'.")
        states_all = np.concatenate([ep.states for ep in eps], axis=0)
        wrenches_all = np.concatenate([ep.wrenches for ep in eps], axis=0)
        mu_vals: List[float] = []
        mass_vals: List[float] = []
        for ep in eps:
            if ep.sample_id not in audit_loader.targets_by_sample_id:
                raise ContractViolationError(f"Missing audit target for train sample_id '{ep.sample_id}'.")
            tgt = audit_loader.targets_by_sample_id[ep.sample_id]
            mu_vals.extend(tgt.step_mu_true.tolist())
            mass_vals.extend(tgt.step_mass_kg.tolist())
            for m in tgt.modes.tolist():
                if 0 <= int(m) < objective_cfg.num_operational_modes:
                    mode_counts[int(m)] += 1

        norm_cfg = normalization_config or {}
        scaling_policy = norm_cfg.get("state_channel_scaling_policy")
        norm_schema_ver = str(norm_cfg.get("normalization_schema_version", SCOPED_V2_NORM_SCHEMA_VERSION))
        min_ch_std = float(norm_cfg.get("min_channel_std", 1e-3))
        by_task[task_name] = compute_train_only_task_stats(
            task=task_name,
            source_split="train",
            train_split_sha256=actual_sha,
            sample_ids=[ep.sample_id for ep in eps],
            states=states_all,
            wrenches=wrenches_all,
            mu_values=np.asarray(mu_vals, dtype=np.float64),
            mass_values=np.asarray(mass_vals, dtype=np.float64),
            min_channel_std=min_ch_std,
            min_target_std_for_supervision=objective_cfg.min_target_std_for_supervision,
            state_channel_scaling_policy=scaling_policy,
            schema_version=norm_schema_ver,
        )

    sids_sha = hashlib.sha256(json.dumps(sorted(train_sids)).encode("utf-8")).hexdigest()
    norm_stats = TrainOnlyNormalizationStats(
        source_split="train",
        train_split_sha256=actual_sha,
        sample_ids_sha256=sids_sha,
        by_task=by_task,
    )
    class_weights = compute_train_only_class_weights(
        mode_counts,
        source_split="train",
        strategy=objective_cfg.class_weight_strategy,
        beta=objective_cfg.class_weight_beta,
        cap=objective_cfg.class_weight_cap,
    )
    return norm_stats, class_weights


def _move_dict_tensors(payload: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in payload.items()
    }


def evaluate_b1_b4_validation(
    *,
    val_ds: HCTTTemporalDataset,
    audit_loader: AuditTargetLoader,
    checkpoint_root: Path | str,
    condition: str = "M0_passive",
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Evaluates frozen Phase 3.4 B1-B3 baselines on Stage 3 validation split ONLY.

    Explicitly documents B1-B4 compatibility limitations without fabricating unsupported metrics.
    """
    ckpt_root = Path(checkpoint_root)
    research_root = ckpt_root.parents[1] if ckpt_root.name == "phase3_4" else None
    if research_root is not None and str(research_root) not in sys.path:
        sys.path.insert(0, str(research_root))

    from integrated.model_training_runner import load_hybrid_checkpoint  # noqa: WPS433

    evaluator = HCTTReadOnlyEvaluator(audit_loader)
    results: Dict[str, Any] = {}
    for task in ("compliant_prelift", "peg_in_hole"):
        task_res: Dict[str, Any] = {}
        for arch_name, fname in (
            ("B1", "b1_deterministic.pt"),
            ("B2", "b2_probabilistic.pt"),
            ("B3", "b3_ensemble.pt"),
        ):
            ckpt_path = ckpt_root / task / condition / fname
            model, _ = load_hybrid_checkpoint(str(ckpt_path))
            metrics = evaluator.evaluate_frozen_baseline_on_dataset(
                model, val_ds, task=task, batch_size=batch_size
            )
            metrics["unsupported_metrics"] = {
                "wrench_mse": "B1-B3 HybridContactStateModel has no wrench prediction head.",
                "friction_r2": "B1-B3 HybridContactStateModel has no latent friction head.",
                "mass_r2": "B1-B3 HybridContactStateModel has no latent mass head.",
            }
            task_res[arch_name] = metrics

        b4_path = ckpt_root / task / condition / "b4_conformal_calibration.json"
        b4_meta = json.loads(b4_path.read_text(encoding="utf-8")) if b4_path.is_file() else {}
        task_res["B4"] = {
            "status": "CONFORMAL_CALIBRATION_ARTIFACT_ONLY",
            "compatibility_note": (
                "B4 wraps B3 with split-conformal quantile calibration rather than an independent "
                "dynamics predictor; trajectory error and mode F1 equal B3, while conformal coverage "
                "on Stage 3 validation requires running B4 calibration wrapper."
            ),
            "artifact_keys": sorted(b4_meta.keys()),
        }
        results[task] = task_res
    return results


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
        self.config_sha256 = compute_config_sha256(self.train_config, self.arch_config)
        self.resume_compatibility_sha256 = compute_resume_compatibility_sha256(self.train_config, self.arch_config)

        set_deterministic_seed(self.train_config.seed)
        self.model = HCTTWorldModel(self.arch_config).to(self.device)
        if self.train_config.objective_version == "v2":
            v2_dict = self.train_config.objective_v2_config or {}
            self.objective_v2_config: Optional[HCTTObjectiveV2Config] = HCTTObjectiveV2Config(**v2_dict)
            self.loss_fn = HCTTMultiObjectiveLossV2(self.objective_v2_config).to(self.device)
            self.objective_sha256 = self.objective_v2_config.config_sha256
        else:
            self.objective_v2_config = None
            self.loss_fn = HCTTMultiObjectiveLoss(self.arch_config).to(self.device)
            self.objective_sha256 = hashlib.sha256(self.arch_config.objective_profile.encode("utf-8")).hexdigest()
        self.normalization_stats: Optional[TrainOnlyNormalizationStats] = None
        self.class_weights: Optional[torch.Tensor] = None
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.train_config.learning_rate,
            weight_decay=self.train_config.weight_decay,
        )
        start_factor = (
            float(self.train_config.initial_learning_rate) / float(self.train_config.learning_rate)
            if self.train_config.initial_learning_rate is not None
            else 0.1
        )
        warmup = LinearLR(
            self.optimizer,
            start_factor=start_factor,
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
        self.best_epoch: Optional[int] = None
        self.epochs_no_improve: int = 0
        self.history: List[Dict[str, Any]] = []
        self.source_authorization_id: Optional[str] = None
        self.run_id: str = self.train_config.experiment_id
        self.resume_provenance: Optional[Dict[str, Any]] = None

    def _resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.repo_root / p)

    def _is_exp3b_config(self) -> bool:
        return self.train_config.experiment_id == SCOPED_EXP3B_EXPERIMENT_ID

    def _is_exp3a_config(self) -> bool:
        norm_schema = str(
            (self.train_config.normalization_config or {}).get(
                "normalization_schema_version", SCOPED_V2_NORM_SCHEMA_VERSION
            )
        )
        return (
            not self._is_exp3b_config()
            and (
                self.train_config.experiment_id == SCOPED_EXP3A_EXPERIMENT_ID
                or norm_schema == SCOPED_EXP3A_NORM_SCHEMA_VERSION
            )
        )

    def assert_training_authorized(
        self,
        auth_artifact_path: Optional[Path | str] = None,
        entry_point: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if self.train_config.objective_version == "v2":
            if TRAINING_PERMITTED != 0 or EXECUTION_AUTHORIZED != 0:
                raise TrainingAuthorizationError(
                    f"Experiment 2/3A/3B (v2) cannot bypass scoped authorization via global flags "
                    f"(TRAINING_PERMITTED={TRAINING_PERMITTED}, EXECUTION_AUTHORIZED={EXECUTION_AUTHORIZED})."
                )
            norm_schema = str(
                (self.train_config.normalization_config or {}).get(
                    "normalization_schema_version", SCOPED_V2_NORM_SCHEMA_VERSION
                )
            )
            if self._is_exp3b_config():
                return verify_scoped_training_authorization_exp3b(
                    auth_artifact_path,
                    experiment_id=self.train_config.experiment_id,
                    model_identifier=self.arch_config.model_identifier,
                    resolved_runtime_config_sha256=self.config_sha256,
                    parent_checkpoint_sha256=self.train_config.parent_checkpoint_sha256,
                    train_split_sha256=self.train_config.expected_train_split_sha256,
                    val_split_sha256=self.train_config.expected_val_split_sha256,
                    epochs=self.train_config.epochs,
                    batch_size=self.train_config.batch_size,
                    seed=self.train_config.seed,
                    objective_sha256=self.objective_sha256,
                    output_dir=self.train_config.output_dir,
                    checkpoint_dir=self.train_config.checkpoint_dir,
                    entry_point=entry_point,
                    candidate_config_sha256=self.train_config.candidate_config_sha256,
                    objective_version=(
                        self.objective_v2_config.objective_version
                        if self.objective_v2_config is not None
                        else SCOPED_EXP3A_OBJECTIVE_VERSION
                    ),
                    task_sampler_version=TASK_SAMPLER_VERSION,
                    normalization_schema_version=norm_schema,
                )
            if self._is_exp3a_config():
                return verify_scoped_training_authorization_exp3a(
                    auth_artifact_path,
                    experiment_id=self.train_config.experiment_id,
                    model_identifier=self.arch_config.model_identifier,
                    resolved_runtime_config_sha256=self.config_sha256,
                    parent_checkpoint_sha256=self.train_config.parent_checkpoint_sha256,
                    train_split_sha256=self.train_config.expected_train_split_sha256,
                    val_split_sha256=self.train_config.expected_val_split_sha256,
                    epochs=self.train_config.epochs,
                    batch_size=self.train_config.batch_size,
                    seed=self.train_config.seed,
                    objective_sha256=self.objective_sha256,
                    output_dir=self.train_config.output_dir,
                    checkpoint_dir=self.train_config.checkpoint_dir,
                    entry_point=entry_point,
                    candidate_config_sha256=self.train_config.candidate_config_sha256,
                    objective_version=(
                        self.objective_v2_config.objective_version
                        if self.objective_v2_config is not None
                        else SCOPED_EXP3A_OBJECTIVE_VERSION
                    ),
                    task_sampler_version=TASK_SAMPLER_VERSION,
                    normalization_schema_version=norm_schema,
                )
            return verify_scoped_training_authorization_v2(
                auth_artifact_path,
                experiment_id=self.train_config.experiment_id,
                model_identifier=self.arch_config.model_identifier,
                resolved_runtime_config_sha256=self.config_sha256,
                parent_checkpoint_sha256=self.train_config.parent_checkpoint_sha256,
                train_split_sha256=self.train_config.expected_train_split_sha256,
                val_split_sha256=self.train_config.expected_val_split_sha256,
                epochs=self.train_config.epochs,
                batch_size=self.train_config.batch_size,
                seed=self.train_config.seed,
                objective_sha256=self.objective_sha256,
                output_dir=self.train_config.output_dir,
                checkpoint_dir=self.train_config.checkpoint_dir,
                entry_point=entry_point,
                candidate_config_sha256=self.train_config.candidate_config_sha256,
                objective_version=(
                    self.objective_v2_config.objective_version
                    if self.objective_v2_config is not None
                    else SCOPED_V2_OBJECTIVE_VERSION
                ),
                task_sampler_version=TASK_SAMPLER_VERSION,
                normalization_schema_version=SCOPED_V2_NORM_SCHEMA_VERSION,
            )
        if TRAINING_PERMITTED == 1 and EXECUTION_AUTHORIZED == 1:
            return None
        return verify_scoped_training_authorization(
            auth_artifact_path,
            experiment_id=self.train_config.experiment_id,
            model_identifier=self.arch_config.model_identifier,
            config_sha256=self.config_sha256,
            train_split_sha256=self.train_config.expected_train_split_sha256,
            val_split_sha256=self.train_config.expected_val_split_sha256,
            epochs=self.train_config.epochs,
            batch_size=self.train_config.batch_size,
            seed=self.train_config.seed,
            entry_point=entry_point,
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

        # Strict holdout isolation: only allowlisted train & val IDs are opened in NPZ or audit loaders.
        train_ds = HCTTTemporalDataset(prod_root / "training", allowed_sample_ids=train_ids)
        val_ds = HCTTTemporalDataset(prod_root / "training", allowed_sample_ids=val_ids)
        allowed_tv_ids = sorted(set(train_ids) | set(val_ids))
        audit_loader = AuditTargetLoader(prod_root, allowed_sample_ids=allowed_tv_ids)

        fingerprints = {
            "train_split_sha256": train_sha,
            "val_split_sha256": val_sha,
            "calib_split_sha256": calib_sha,
            "accepted_manifest_sha256": str(manifest.get("accepted_manifest_sha256", "")),
            "audit_manifest_sha256": str(manifest.get("audit_manifest_sha256", "")),
        }
        return train_ds, val_ds, audit_loader, fingerprints

    def _run_no_grad_smoke_batch(
        self,
        ds: HCTTTemporalDataset,
        audit_loader: AuditTargetLoader,
        *,
        task: str,
        split_name: str,
    ) -> Dict[str, Any]:
        batches = ds.iter_homogeneous_batches(
            batch_size=min(16, self.train_config.batch_size), task=task, shuffle=False
        )
        if not batches:
            raise ContractViolationError(f"No homogeneous batches found for task '{task}' in '{split_name}' split")
        b = batches[0]
        mi, st = split_batch_inputs_and_targets(b)
        at = audit_loader.get_batch_targets(
            b["sample_ids"], b["anchor_steps"], st["future_mask"], horizon=self.arch_config.max_future_horizon
        )
        out = self.model(**_move_dict_tensors(mi, self.device))
        for v in out.values():
            if isinstance(v, torch.Tensor) and not torch.isfinite(v).all():
                raise ContractViolationError(
                    f"Non-finite model output during preflight for task '{task}' on '{split_name}' split"
                )
        losses = self._compute_losses(task=task, outputs=out, sim_targets=st, audit_targets=at)
        if not torch.isfinite(losses["loss_total"]):
            raise ContractViolationError(
                f"Non-finite preflight loss for task '{task}' on '{split_name}' split"
            )
        if self.train_config.objective_version == "v2":
            return losses["component_breakdown"]
        return {
            "loss_total": float(losses["loss_total"].item()),
            "l_sim_dynamics": float(losses["l_sim_dynamics"].item()),
            "l_mode_focal": float(losses["l_mode_focal"].item()),
            "l_sys_id": float(losses["l_sys_id"].item()),
            "l_distill": float(losses["l_distill"].item()),
        }

    @staticmethod
    def _build_objective_contribution_diagnostics(breakdown: Dict[str, Any]) -> Dict[str, Any]:
        if "components" in breakdown:
            total = float(breakdown.get("total_loss", 0.0))
            percentages: Dict[str, float] = {}
            dominant_name: Optional[str] = None
            dominant_pct = -1.0
            for name, comp in breakdown["components"].items():
                active = bool(comp.get("active", False))
                contrib = float(comp.get("weighted_contribution", 0.0))
                pct = (100.0 * contrib / total) if (active and total > 0.0) else 0.0
                percentages[name] = pct
                if active and pct > dominant_pct:
                    dominant_pct = pct
                    dominant_name = name
            return {
                "total_loss": total,
                "percentage_of_total": percentages,
                "dominant_component": dominant_name,
                "dominant_percentage": max(0.0, dominant_pct),
            }
        total = float(breakdown.get("loss_total", 0.0))
        percentages = {
            k: (100.0 * float(v) / total) if total > 0.0 else 0.0
            for k, v in breakdown.items()
            if k != "loss_total"
        }
        return {"total_loss": total, "percentage_of_total": percentages}

    def _build_normalization_diagnostics(self) -> Optional[Dict[str, Any]]:
        if self.normalization_stats is None:
            return None
        norm_cfg = self.train_config.normalization_config or {}
        floor = float(norm_cfg.get("min_channel_std", 1e-3))

        def _summarize_stds(stds: Tuple[float, ...]) -> Dict[str, Any]:
            arr = np.asarray(stds, dtype=np.float64)
            at_floor = [int(i) for i, val in enumerate(arr.tolist()) if val <= floor + 1e-9]
            return {
                "stds": [float(x) for x in arr.tolist()],
                "min": float(arr.min()),
                "median": float(np.median(arr)),
                "max": float(arr.max()),
                "num_channels": int(arr.size),
                "num_at_floor": len(at_floor),
                "floor_channel_indices": at_floor,
            }

        by_task: Dict[str, Any] = {}
        for task, tstats in self.normalization_stats.by_task.items():
            by_task[task] = {
                "stats_sha256": tstats.stats_sha256,
                "min_channel_std_floor": floor,
                "state_std_summary": _summarize_stds(tstats.state_std),
                "wrench_std_summary": _summarize_stds(tstats.wrench_std),
            }
        return {
            "schema_version": self.normalization_stats.schema_version,
            "stats_sha256": self.normalization_stats.stats_sha256,
            "class_weights": (
                [float(x) for x in self.class_weights.detach().cpu().tolist()]
                if self.class_weights is not None
                else None
            ),
            "by_task": by_task,
        }

    def preflight_verify(
        self,
        *,
        initialize_from: Optional[Path | str] = None,
        resume_from: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        """Runs read-only dataset, fingerprint, and train/val single-batch no-grad verification."""
        if resume_from is not None:
            raise ContractViolationError("--resume cannot be combined with --preflight-only")

        if initialize_from is not None:
            parent_sha = self.initialize_from_parent_checkpoint(initialize_from)
            initialization_status = "parent_initialized"
            is_random_init_smoke_test = False
            smoke_test_label = "parent_initialized_qualification"
        else:
            parent_sha = None
            initialization_status = "random_initialized"
            is_random_init_smoke_test = True
            smoke_test_label = "SMOKE_TEST_ONLY_RANDOM_INIT"

        train_ds, val_ds, audit_loader, fingerprints = self.load_verified_datasets()
        if self.train_config.objective_version == "v2":
            self.prepare_v2_statistics(
                train_ds=train_ds,
                audit_loader=audit_loader,
                val_sample_ids=[ep.sample_id for ep in val_ds.episodes],
            )
        self.model.eval()

        if self.train_config.task_sampling_strategy in ("oversample_smaller", "undersample_larger"):
            train_batches, sampler_summary = build_task_balanced_batches(
                train_ds,
                batch_size=self.train_config.batch_size,
                seed=self.train_config.seed,
                strategy=self.train_config.task_sampling_strategy,
                val_sample_ids=[ep.sample_id for ep in val_ds.episodes],
            )
        else:
            train_batches = interleave_task_batches(
                train_ds, batch_size=self.train_config.batch_size, seed=self.train_config.seed, shuffle=False
            )
            sampler_summary = None
        val_batches = interleave_task_batches(
            val_ds, batch_size=self.train_config.batch_size, seed=self.train_config.seed, shuffle=False
        )

        train_batch_summaries: Dict[str, Dict[str, Any]] = {}
        val_batch_summaries: Dict[str, Dict[str, Any]] = {}
        with torch.no_grad():
            for task in ("compliant_prelift", "peg_in_hole"):
                train_batch_summaries[task] = self._run_no_grad_smoke_batch(
                    train_ds, audit_loader, task=task, split_name="train"
                )
                val_batch_summaries[task] = self._run_no_grad_smoke_batch(
                    val_ds, audit_loader, task=task, split_name="val"
                )

        objective_diagnostics = {
            "train": {
                task: self._build_objective_contribution_diagnostics(bd)
                for task, bd in train_batch_summaries.items()
            },
            "val": {
                task: self._build_objective_contribution_diagnostics(bd)
                for task, bd in val_batch_summaries.items()
            },
        }

        return {
            "preflight_ok": True,
            "initialization_status": initialization_status,
            "parent_checkpoint_sha256": parent_sha,
            "is_random_init_smoke_test": is_random_init_smoke_test,
            "smoke_test_label": smoke_test_label,
            "objective_version": self.train_config.objective_version,
            "objective_sha256": self.objective_sha256,
            "training_permitted": TRAINING_PERMITTED,
            "execution_authorized": EXECUTION_AUTHORIZED,
            "device": str(self.device),
            "config_sha256": self.config_sha256,
            "parameter_summary": self.model.parameter_summary(),
            "train_episodes": len(train_ds.episodes),
            "train_windows": len(train_ds.windows),
            "train_batches_per_epoch": len(train_batches),
            "val_episodes": len(val_ds.episodes),
            "val_windows": len(val_ds.windows),
            "val_batches_per_epoch": len(val_batches),
            "sampler_summary": asdict(sampler_summary) if sampler_summary is not None else None,
            "fingerprints": fingerprints,
            "sample_no_grad_losses": train_batch_summaries,
            "train_no_grad_losses": train_batch_summaries,
            "val_no_grad_losses": val_batch_summaries,
            "validation_smoke_test_scope": "single_homogeneous_batch_per_task_only_not_full_validation_eval",
            "objective_diagnostics": objective_diagnostics,
            "normalization_diagnostics": self._build_normalization_diagnostics(),
        }

    def prepare_v2_statistics(
        self,
        *,
        train_ds: HCTTTemporalDataset,
        audit_loader: AuditTargetLoader,
        val_sample_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[TrainOnlyNormalizationStats, torch.Tensor]:
        if self.objective_v2_config is None:
            raise ContractViolationError("prepare_v2_statistics requires objective_version == 'v2'")
        stats, cw = compute_train_only_normalization_bundle(
            train_ds=train_ds,
            audit_loader=audit_loader,
            expected_train_split_sha256=self.train_config.expected_train_split_sha256,
            objective_cfg=self.objective_v2_config,
            val_sample_ids=val_sample_ids,
            normalization_config=self.train_config.normalization_config,
        )
        self.normalization_stats = stats
        self.class_weights = cw.to(self.device)
        return stats, cw

    def _compute_losses(
        self,
        *,
        task: str,
        outputs: Dict[str, torch.Tensor],
        sim_targets: Dict[str, torch.Tensor],
        audit_targets: Dict[str, Any],
    ) -> Dict[str, Any]:
        st_dev = _move_dict_tensors(sim_targets, self.device)
        at_dev = _move_dict_tensors(audit_targets, self.device)
        if self.train_config.objective_version == "v2":
            if self.normalization_stats is None or self.class_weights is None:
                raise ContractViolationError(
                    "v2 objective requires verified train-only normalization_stats and class_weights (fail-closed)"
                )
            if task not in self.normalization_stats.by_task:
                raise ContractViolationError(f"Missing train-only normalization stats for task '{task}'")
            return self.loss_fn(
                task=task,
                outputs=outputs,
                sim_targets=st_dev,
                audit_targets=at_dev,
                task_stats=self.normalization_stats.by_task[task],
                class_weights=self.class_weights,
            )
        return self.loss_fn(outputs, st_dev, at_dev)

    def _arch_config_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self.arch_config), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _task_sampler_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(
                {
                    "task_sampler_version": TASK_SAMPLER_VERSION,
                    "task_sampling_strategy": self.train_config.task_sampling_strategy,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    def _class_weights_sha256(self) -> str:
        if self.class_weights is None:
            raise ContractViolationError("class_weights must be prepared before hashing")
        vals = [round(float(x), 7) for x in self.class_weights.detach().cpu().tolist()]
        return hashlib.sha256(json.dumps(vals, separators=(",", ":")).encode("utf-8")).hexdigest()

    def initialize_from_parent_checkpoint(
        self,
        parent_ckpt_path: Path | str,
        *,
        expected_sha256: Optional[str] = None,
    ) -> str:
        """Weights-only parent initialization with SHA-256 & architecture verification.

        Does NOT restore optimizer, scheduler, epoch, global_step, or RNG state.
        """
        path = Path(parent_ckpt_path)
        if not path.is_file():
            raise ContractViolationError(f"Parent checkpoint not found: {path}")
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        pinned_sha = expected_sha256 or self.train_config.parent_checkpoint_sha256
        if not pinned_sha:
            raise ContractViolationError("expected_sha256 or parent_checkpoint_sha256 is required for parent initialization")
        if actual_sha != pinned_sha:
            raise ContractViolationError(f"Parent checkpoint SHA-256 mismatch: {actual_sha} != {pinned_sha}")

        payload = torch.load(path, map_location=self.device, weights_only=False)
        if "model_state_dict" not in payload or "arch_config" not in payload:
            raise ContractViolationError("Parent checkpoint missing model_state_dict or arch_config")

        parent_arch = HCTTArchitectureConfig(**payload["arch_config"])
        if parent_arch != self.arch_config:
            raise ContractViolationError("Parent checkpoint architecture incompatible with current HCTTArchitectureConfig")

        self.model.load_state_dict(payload["model_state_dict"])
        return actual_sha

    def save_checkpoint(self, path: Path | str, *, epoch: int, fingerprints: Dict[str, str], val_loss: float) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rng_state: Dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        payload = {
            "arch_config": asdict(self.arch_config),
            "train_config": self.train_config.to_dict(),
            "config_sha256": self.config_sha256,
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "best_val_loss": float(self.best_val_loss),
            "best_epoch": self.best_epoch,
            "epochs_no_improve": int(self.epochs_no_improve),
            "history": list(self.history),
            "source_authorization_id": self.source_authorization_id,
            "run_id": self.run_id,
            "resume_provenance": dict(self.resume_provenance) if self.resume_provenance is not None else None,
            "val_loss": float(val_loss),
            "fingerprints": dict(fingerprints),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "rng_state": rng_state,
        }
        if self.train_config.objective_version == "v2":
            if self.normalization_stats is None or self.class_weights is None:
                raise ContractViolationError(
                    "Cannot save v2 checkpoint before normalization_stats and class_weights are prepared"
                )
            payload["objective_version"] = "v2"
            payload["objective_sha256"] = self.objective_sha256
            payload["resume_compatibility_sha256"] = self.resume_compatibility_sha256
            payload["arch_config_sha256"] = self._arch_config_sha256()
            payload["task_sampler_version"] = TASK_SAMPLER_VERSION
            payload["task_sampling_strategy"] = self.train_config.task_sampling_strategy
            payload["task_sampler_sha256"] = self._task_sampler_sha256()
            payload["parent_checkpoint_sha256"] = self.train_config.parent_checkpoint_sha256
            payload["normalization_stats_sha256"] = self.normalization_stats.stats_sha256
            payload["class_weights_sha256"] = self._class_weights_sha256()
            payload["seed"] = self.train_config.seed
            if any(ts.effective_state_scales is not None for ts in self.normalization_stats.by_task.values()):
                payload["state_scaling_metadata"] = {
                    t_name: {
                        "effective_state_scales": list(ts.effective_state_scales or ()),
                        "group_reference_stds": dict(ts.group_reference_stds or {}),
                        "scaling_policy_sha256": ts.scaling_policy_sha256,
                        "schema_version": ts.schema_version,
                    }
                    for t_name, ts in self.normalization_stats.by_task.items()
                }
        torch.save(payload, out_path)
        return out_path

    def _validate_checkpoint_metadata(
        self,
        payload: Dict[str, Any],
        *,
        expected_fingerprints: Optional[Dict[str, str]] = None,
        allow_resume_output_override: bool = False,
        expected_source_config_sha256: Optional[str] = None,
    ) -> None:
        ckpt_cfg_sha = payload.get("config_sha256")
        if allow_resume_output_override:
            if expected_source_config_sha256 is not None and ckpt_cfg_sha != expected_source_config_sha256:
                raise ContractViolationError(
                    f"Checkpoint source config_sha256 mismatch: {ckpt_cfg_sha} != {expected_source_config_sha256}"
                )
            if "train_config" not in payload or "arch_config" not in payload:
                raise ContractViolationError("Checkpoint missing train_config or arch_config for resume verification")
            ckpt_tc_dict = dict(payload["train_config"])
            ckpt_tc_dict["candidate_config_sha256"] = self.train_config.candidate_config_sha256
            ckpt_compat_sha = compute_resume_compatibility_sha256(
                HCTTTrainingConfig(**ckpt_tc_dict),
                HCTTArchitectureConfig(**payload["arch_config"]),
            )
            if ckpt_compat_sha != self.resume_compatibility_sha256:
                raise ContractViolationError(
                    f"Checkpoint resume_compatibility_sha256 mismatch: {ckpt_compat_sha} != {self.resume_compatibility_sha256}"
                )
            if (
                "resume_compatibility_sha256" in payload
                and payload["resume_compatibility_sha256"] != self.resume_compatibility_sha256
            ):
                raise ContractViolationError("Checkpoint stored resume_compatibility_sha256 mismatch")
        elif ckpt_cfg_sha != self.config_sha256:
            raise ContractViolationError(
                f"Checkpoint config_sha256 mismatch: {ckpt_cfg_sha} != {self.config_sha256}"
            )

        ckpt_fp = payload.get("fingerprints", {})
        if ckpt_fp.get("train_split_sha256") != self.train_config.expected_train_split_sha256:
            raise ContractViolationError(
                f"Checkpoint train_split_sha256 mismatch: {ckpt_fp.get('train_split_sha256')} != "
                f"{self.train_config.expected_train_split_sha256}"
            )
        if ckpt_fp.get("val_split_sha256") != self.train_config.expected_val_split_sha256:
            raise ContractViolationError(
                f"Checkpoint val_split_sha256 mismatch: {ckpt_fp.get('val_split_sha256')} != "
                f"{self.train_config.expected_val_split_sha256}"
            )
        if expected_fingerprints is not None:
            for k, expected_v in expected_fingerprints.items():
                if ckpt_fp.get(k) != expected_v:
                    raise ContractViolationError(
                        f"Checkpoint fingerprint '{k}' mismatch: {ckpt_fp.get(k)} != {expected_v}"
                    )
        if self.train_config.objective_version == "v2":
            if self.normalization_stats is None or self.class_weights is None:
                raise ContractViolationError(
                    "Cannot restore v2 checkpoint before normalization_stats and class_weights are prepared"
                )
            if payload.get("objective_sha256") != self.objective_sha256:
                raise ContractViolationError(
                    f"Checkpoint objective_sha256 mismatch: {payload.get('objective_sha256')} != {self.objective_sha256}"
                )
            if payload.get("arch_config_sha256") != self._arch_config_sha256():
                raise ContractViolationError("Checkpoint arch_config_sha256 mismatch")
            if payload.get("task_sampler_sha256") != self._task_sampler_sha256():
                raise ContractViolationError("Checkpoint task_sampler_sha256 mismatch")
            if payload.get("parent_checkpoint_sha256") != self.train_config.parent_checkpoint_sha256:
                raise ContractViolationError("Checkpoint parent_checkpoint_sha256 mismatch")
            if payload.get("normalization_stats_sha256") != self.normalization_stats.stats_sha256:
                raise ContractViolationError("Checkpoint normalization_stats_sha256 mismatch")
            if payload.get("class_weights_sha256") != self._class_weights_sha256():
                raise ContractViolationError("Checkpoint class_weights_sha256 mismatch")

        for req_k in (
            "model_state_dict",
            "optimizer_state_dict",
            "scheduler_state_dict",
            "rng_state",
            "epoch",
            "global_step",
            "best_val_loss",
            "val_loss",
        ):
            if req_k not in payload or payload[req_k] is None:
                raise ContractViolationError(f"Checkpoint missing required state field '{req_k}'")
        rng_st = payload["rng_state"]
        if not isinstance(rng_st, dict) or not all(k in rng_st for k in ("python", "numpy", "torch_cpu")):
            raise ContractViolationError("Checkpoint rng_state missing required python/numpy/torch_cpu keys")
        epoch_val = payload.get("epoch")
        if isinstance(epoch_val, bool) or not isinstance(epoch_val, int):
            raise ContractViolationError(f"Checkpoint invalid epoch value: {epoch_val!r}")
        if "epochs_no_improve" in payload:
            eni = payload["epochs_no_improve"]
            if eni is None or isinstance(eni, bool) or not isinstance(eni, int) or eni < 0:
                raise ContractViolationError(f"Checkpoint invalid epochs_no_improve value: {eni!r}")
        else:
            best_ep = payload.get("best_epoch")
            if best_ep is None or isinstance(best_ep, bool) or not isinstance(best_ep, int) or best_ep < 1 or best_ep > epoch_val:
                raise ContractViolationError(
                    f"Cannot derive legacy epochs_no_improve: invalid best_epoch={best_ep!r} for epoch={epoch_val}"
                )

    def load_checkpoint(
        self,
        path: Path | str,
        *,
        expected_fingerprints: Optional[Dict[str, str]] = None,
        allow_resume_output_override: bool = False,
        expected_source_config_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self._validate_checkpoint_metadata(
            payload,
            expected_fingerprints=expected_fingerprints,
            allow_resume_output_override=allow_resume_output_override,
            expected_source_config_sha256=expected_source_config_sha256,
        )

        self.model.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.scheduler.load_state_dict(payload["scheduler_state_dict"])
        self.start_epoch = int(payload["epoch"])
        self.global_step = int(payload["global_step"])
        self.best_val_loss = float(payload["best_val_loss"])
        self.best_epoch = payload.get("best_epoch")

        if "epochs_no_improve" in payload:
            self.epochs_no_improve = int(payload["epochs_no_improve"])
        else:
            if self.best_epoch is None or int(self.best_epoch) < 1 or int(self.best_epoch) > self.start_epoch:
                raise ContractViolationError(
                    f"Cannot derive legacy epochs_no_improve: invalid best_epoch={self.best_epoch!r} "
                    f"for start_epoch={self.start_epoch}"
                )
            self.epochs_no_improve = int(self.start_epoch) - int(self.best_epoch)
        self.history = list(payload.get("history", []))

        rng_state = payload.get("rng_state")
        if rng_state is None:
            raise ContractViolationError("Checkpoint missing required rng_state for deterministic resume")
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch_cpu"].detach().cpu())
        if rng_state.get("torch_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.detach().cpu() for s in rng_state["torch_cuda"]])
        return payload

    @staticmethod
    def _capture_checkpoint_snapshot(src_path: Path, snap_dir: Path, label: str) -> Tuple[Path, str]:
        if not src_path.is_file():
            raise ContractViolationError(f"Source {label} checkpoint not found: {src_path}")
        snap_path = snap_dir / f"{label}_{uuid.uuid4().hex}.pt"
        data = src_path.read_bytes()
        with open(snap_path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return snap_path, hashlib.sha256(data).hexdigest()

    @staticmethod
    def _is_same_or_nested(path_a: Path, path_b: Path) -> bool:
        ra = path_a.resolve()
        rb = path_b.resolve()
        if ra == rb:
            return True
        if ra.is_relative_to(rb) or rb.is_relative_to(ra):
            return True
        if ra.exists() and rb.exists():
            try:
                if os.path.samefile(ra, rb):
                    return True
            except OSError:
                pass
        return False

    def _assert_disjoint_resume_paths(
        self,
        *,
        source_last_ckpt: Path,
        source_best_ckpt: Path,
        ckpt_dir: Path,
        out_dir: Path,
    ) -> None:
        dest_best = ckpt_dir / "best.pt"
        dest_last = ckpt_dir / "last.pt"
        for src in (source_last_ckpt, source_best_ckpt):
            if self._is_same_or_nested(ckpt_dir, src.parent):
                raise ContractViolationError(
                    f"Resume checkpoint_dir ({ckpt_dir}) aliases or overlaps source directory ({src.parent})"
                )
            if self._is_same_or_nested(out_dir, src.parent):
                raise ContractViolationError(
                    f"Resume output_dir ({out_dir}) aliases or overlaps source directory ({src.parent})"
                )
            for dst in (dest_best, dest_last):
                if src.resolve() == dst.resolve():
                    raise ContractViolationError(f"Resume destination ({dst}) aliases source ({src})")
                if src.exists() and dst.exists():
                    try:
                        if os.path.samefile(src, dst):
                            raise ContractViolationError(
                                f"Resume destination ({dst}) shares filesystem identity with source ({src})"
                            )
                    except OSError:
                        pass
                if src.parent.exists() and dst.parent.exists() and src.name == dst.name:
                    try:
                        if os.path.samefile(src.parent, dst.parent):
                            raise ContractViolationError(
                                f"Resume destination directory ({dst.parent}) aliases source directory ({src.parent})"
                            )
                    except OSError:
                        pass

    @staticmethod
    def _is_local_pid_alive(pid: int) -> bool:
        """Fail-closed local process liveness check; returns True if alive or unknown."""
        if pid <= 0:
            return False
        if os.name == "nt":
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                err = ctypes.get_last_error() or kernel32.GetLastError()
                # ERROR_INVALID_PARAMETER (87) -> PID does not exist; ERROR_ACCESS_DENIED (5) -> alive
                if err == 87:
                    return False
                return True
            try:
                exit_code = ctypes.c_ulong()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return True
                return exit_code.value == STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return True

    @classmethod
    def _acquire_stage_lock(cls, lock_path: Path) -> str:
        """Acquires an exclusive stage lock with owner metadata and safe stale-lock recovery."""
        token = uuid.uuid4().hex
        meta = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "token": token,
            "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        payload_bytes = json.dumps(meta, sort_keys=True).encode("utf-8")
        for attempt in range(2):
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, payload_bytes)
                    os.fsync(fd)
                finally:
                    os.close(fd)
                return token
            except FileExistsError:
                if attempt > 0:
                    raise ContractViolationError(f"Staging lock contention on {lock_path}")
                try:
                    existing = json.loads(lock_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise ContractViolationError(
                        f"Staging lock exists and is unreadable/unowned (refusing to delete): {lock_path}"
                    ) from exc
                owner_host = existing.get("host") if isinstance(existing, dict) else None
                owner_pid = existing.get("pid") if isinstance(existing, dict) else None
                if (
                    owner_host != socket.gethostname()
                    or isinstance(owner_pid, bool)
                    or not isinstance(owner_pid, int)
                    or owner_pid <= 0
                ):
                    raise ContractViolationError(
                        f"Staging lock exists for foreign/unknown owner (refusing to delete): {lock_path}"
                    )
                if cls._is_local_pid_alive(owner_pid):
                    raise ContractViolationError(
                        f"Staging lock held by active process pid={owner_pid}: {lock_path}"
                    )
                lock_path.unlink(missing_ok=True)
        raise ContractViolationError(f"Unable to acquire staging lock: {lock_path}")

    @staticmethod
    def _release_stage_lock(lock_path: Path, token: str) -> None:
        try:
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and existing.get("token") == token:
                lock_path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        except Exception:
            pass

    @staticmethod
    def _summarize_restored_history(history: Sequence[Any], start_epoch: int) -> str:
        """Counts distinct valid integer epochs in 1..start_epoch for provenance reporting."""
        expected_epochs = set(range(1, start_epoch + 1))
        valid_distinct_epochs = {
            h["epoch"]
            for h in history
            if isinstance(h, dict)
            and isinstance(h.get("epoch"), int)
            and not isinstance(h.get("epoch"), bool)
            and 1 <= h["epoch"] <= start_epoch
        }
        if start_epoch > 0 and valid_distinct_epochs == expected_epochs:
            return f"AVAILABLE_EPOCHS_1_TO_{start_epoch}"
        if len(valid_distinct_epochs) == 0:
            return f"UNAVAILABLE_PRIOR_TO_RESUME_EPOCH_1_TO_{start_epoch}"
        return f"PARTIAL_HISTORY_{len(valid_distinct_epochs)}_OF_{start_epoch}_EPOCHS"

    @classmethod
    def _atomic_stage_snapshot_no_overwrite(
        cls,
        snapshot_path: Path,
        expected_sha256: str,
        dest_path: Path,
    ) -> None:
        if dest_path.is_symlink():
            raise ContractViolationError(f"Refusing to reuse symlink at destination checkpoint path: {dest_path}")
        if dest_path.exists():
            existing_sha = hashlib.sha256(dest_path.read_bytes()).hexdigest()
            if existing_sha != expected_sha256:
                raise ContractViolationError(
                    f"Conflicting checkpoint file at {dest_path} (sha256 {existing_sha} != {expected_sha256})"
                )
            return

        tmp_path = dest_path.with_name(f".{dest_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            data = snapshot_path.read_bytes()
            with open(tmp_path, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            staged_sha = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
            if staged_sha != expected_sha256:
                raise ContractViolationError(f"Staged temp checkpoint hash mismatch at {tmp_path}")
            try:
                os.link(tmp_path, dest_path)
            except FileExistsError:
                existing_sha = hashlib.sha256(dest_path.read_bytes()).hexdigest()
                if existing_sha != expected_sha256:
                    raise ContractViolationError(
                        f"Conflicting checkpoint file appeared at {dest_path} (sha256 {existing_sha} != {expected_sha256})"
                    )
            except OSError:
                lock_path = dest_path.with_name(f".{dest_path.name}.stage.lock")
                lock_token = cls._acquire_stage_lock(lock_path)
                try:
                    if dest_path.exists():
                        existing_sha = hashlib.sha256(dest_path.read_bytes()).hexdigest()
                        if existing_sha != expected_sha256:
                            raise ContractViolationError(f"Conflicting checkpoint file at {dest_path}")
                    else:
                        os.replace(tmp_path, dest_path)
                finally:
                    cls._release_stage_lock(lock_path, lock_token)
            final_sha = hashlib.sha256(dest_path.read_bytes()).hexdigest()
            if final_sha != expected_sha256:
                raise ContractViolationError(f"Published checkpoint hash mismatch at {dest_path}")
        finally:
            tmp_path.unlink(missing_ok=True)

    def _validate_source_best_checkpoint(
        self,
        best_snapshot_path: Path,
        *,
        expected_sha256: str,
        expected_fingerprints: Dict[str, str],
        expected_source_config_sha256: Optional[str],
    ) -> Dict[str, Any]:
        snap_sha = hashlib.sha256(best_snapshot_path.read_bytes()).hexdigest()
        if snap_sha != expected_sha256:
            raise ContractViolationError(f"Source best.pt snapshot SHA-256 mismatch: {snap_sha} != {expected_sha256}")
        payload = torch.load(best_snapshot_path, map_location="cpu", weights_only=False)
        self._validate_checkpoint_metadata(
            payload,
            expected_fingerprints=expected_fingerprints,
            allow_resume_output_override=True,
            expected_source_config_sha256=None,
        )
        best_arch = HCTTArchitectureConfig(**payload["arch_config"])
        if best_arch != self.arch_config:
            raise ContractViolationError("Source best.pt architecture incompatible with HCTTArchitectureConfig")
        model_sd = self.model.state_dict()
        best_sd = payload["model_state_dict"]
        if set(best_sd.keys()) != set(model_sd.keys()):
            raise ContractViolationError("Source best.pt model_state_dict keys incompatible with HCTTWorldModel")
        for k, ref_t in model_sd.items():
            if tuple(best_sd[k].shape) != tuple(ref_t.shape):
                raise ContractViolationError(f"Source best.pt tensor shape mismatch for '{k}'")
        return payload

    def _prepare_isolated_resume_directories(
        self,
        *,
        source_last_ckpt: Path,
        source_best_ckpt: Path,
        last_snapshot_path: Path,
        best_snapshot_path: Path,
        src_last_sha: str,
        src_best_sha: str,
    ) -> Tuple[Path, Path]:
        ckpt_dir = self._resolve_path(self.train_config.checkpoint_dir)
        out_dir = self._resolve_path(self.train_config.output_dir)
        self._assert_disjoint_resume_paths(
            source_last_ckpt=source_last_ckpt,
            source_best_ckpt=source_best_ckpt,
            ckpt_dir=ckpt_dir,
            out_dir=out_dir,
        )
        if (out_dir / "training_report.json").exists():
            raise ContractViolationError(f"Conflicting training_report.json already exists in {out_dir}")

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        self._atomic_stage_snapshot_no_overwrite(best_snapshot_path, src_best_sha, ckpt_dir / "best.pt")
        self._atomic_stage_snapshot_no_overwrite(last_snapshot_path, src_last_sha, ckpt_dir / "last.pt")
        return ckpt_dir, out_dir

    def _evaluate_best_checkpoint_on_val(
        self,
        *,
        best_ckpt_path: Path,
        val_ds: HCTTTemporalDataset,
        audit_loader: AuditTargetLoader,
        fingerprints: Dict[str, str],
    ) -> Dict[str, Any]:
        """Restores best.pt prior to final validation evaluation."""
        saved_state = (self.start_epoch, self.global_step, self.epochs_no_improve, list(self.history))
        best_payload = self.load_checkpoint(
            best_ckpt_path,
            expected_fingerprints=fingerprints,
            allow_resume_output_override=(self.resume_provenance is not None),
        )
        self.start_epoch, self.global_step, self.epochs_no_improve, self.history = saved_state
        evaluator = HCTTReadOnlyEvaluator(audit_loader)
        self.model.to("cpu")
        try:
            val_eval = evaluator.evaluate_hctt(self.model, val_ds, batch_size=self.train_config.batch_size)
        finally:
            self.model.to(self.device)
        return {
            "selected_checkpoint_path": str(best_ckpt_path),
            "selected_checkpoint_epoch": int(best_payload["epoch"]),
            "best_val_loss": float(best_payload["val_loss"]),
            "val_evaluation": val_eval,
        }

    def train(
        self,
        resume_from: Optional[Path | str] = None,
        initialize_from: Optional[Path | str] = None,
        auth_artifact_path: Optional[Path | str] = None,
        entry_point: Optional[str] = SCOPED_ENTRY_POINT,
        *,
        source_best_checkpoint: Optional[Path | str] = None,
        original_auth_artifact_path: Optional[Path | str] = None,
        original_authorization_id: str = SCOPED_V2_AUTHORIZATION_ID,
        original_authorization_integrity_sha256: Optional[str] = None,
        expected_original_config_sha256: Optional[str] = None,
        resume_run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Executes HCTT-256 training ONLY when human authorization is granted."""
        if resume_from is not None and initialize_from is not None:
            raise ContractViolationError("Cannot specify both resume_from and initialize_from")

        is_v2_resume = resume_from is not None and self.train_config.objective_version == "v2"
        auth_meta: Optional[Dict[str, Any]] = None
        src_last_sha: Optional[str] = None
        src_best_sha: Optional[str] = None
        consumed_at_utc: Optional[str] = None

        if is_v2_resume:
            assert resume_from is not None
            src_last_path = Path(resume_from)
            src_best_path = (
                Path(source_best_checkpoint)
                if source_best_checkpoint is not None
                else (src_last_path.parent / "best.pt")
            )
            with tempfile.TemporaryDirectory(prefix="hctt_resume_snap_") as snap_tmp_dir:
                snap_dir = Path(snap_tmp_dir)
                last_snap, src_last_sha = self._capture_checkpoint_snapshot(src_last_path, snap_dir, "last")
                best_snap, src_best_sha = self._capture_checkpoint_snapshot(src_best_path, snap_dir, "best")

                orig_auth_integrity = original_authorization_integrity_sha256
                if orig_auth_integrity is None and original_auth_artifact_path is not None:
                    orig_p = Path(original_auth_artifact_path)
                    if not orig_p.is_file():
                        raise TrainingAuthorizationError(
                            f"Original consumed authorization artifact not found: {orig_p}"
                        )
                    orig_art = json.loads(orig_p.read_text(encoding="utf-8"))
                    orig_auth_integrity = str(orig_art.get("integrity_sha256", ""))

                # Stage A: Pre-deserialization authorization BEFORE any torch.load()
                auth_meta = verify_scoped_resume_authorization_v2(
                    auth_artifact_path,
                    experiment_id=self.train_config.experiment_id,
                    model_identifier=self.arch_config.model_identifier,
                    original_authorization_id=original_authorization_id,
                    original_authorization_integrity_sha256=orig_auth_integrity or "",
                    resume_checkpoint_sha256=src_last_sha,
                    source_best_checkpoint_sha256=src_best_sha,
                    candidate_config_sha256=self.train_config.candidate_config_sha256 or "",
                    resolved_runtime_config_sha256=expected_original_config_sha256,
                    resume_compatibility_sha256=self.resume_compatibility_sha256,
                    objective_version=(
                        self.objective_v2_config.objective_version
                        if self.objective_v2_config is not None
                        else SCOPED_V2_OBJECTIVE_VERSION
                    ),
                    objective_sha256=self.objective_sha256,
                    task_sampler_version=TASK_SAMPLER_VERSION,
                    normalization_schema_version=SCOPED_V2_NORM_SCHEMA_VERSION,
                    train_split_sha256=self.train_config.expected_train_split_sha256,
                    val_split_sha256=self.train_config.expected_val_split_sha256,
                    start_epoch=None,
                    max_epochs=self.train_config.epochs,
                    global_step=None,
                    batch_size=self.train_config.batch_size,
                    seed=self.train_config.seed,
                    output_dir=self.train_config.output_dir,
                    checkpoint_dir=self.train_config.checkpoint_dir,
                    entry_point=entry_point,
                    original_auth_artifact_path=original_auth_artifact_path,
                )

                train_ds, val_ds, audit_loader, fingerprints = self.load_verified_datasets()
                self.prepare_v2_statistics(
                    train_ds=train_ds,
                    audit_loader=audit_loader,
                    val_sample_ids=[ep.sample_id for ep in val_ds.episodes],
                )

                # Stage B: Deserialize approved last.pt snapshot and verify metadata
                last_payload = self.load_checkpoint(
                    last_snap,
                    expected_fingerprints=fingerprints,
                    allow_resume_output_override=True,
                    expected_source_config_sha256=auth_meta["resolved_runtime_config_sha256"],
                )
                if int(last_payload["epoch"]) != int(auth_meta["start_epoch"]):
                    raise TrainingAuthorizationError(
                        f"Stage B mismatch: checkpoint epoch={last_payload['epoch']} != authorized start_epoch={auth_meta['start_epoch']}"
                    )
                if int(last_payload["global_step"]) != int(auth_meta["global_step"]):
                    raise TrainingAuthorizationError(
                        f"Stage B mismatch: checkpoint global_step={last_payload['global_step']} != authorized global_step={auth_meta['global_step']}"
                    )
                if int(self.train_config.epochs) - self.start_epoch != int(auth_meta["remaining_epochs"]):
                    raise TrainingAuthorizationError("Stage B mismatch: remaining_epochs inconsistent with schedule")

                if self.epochs_no_improve >= self.train_config.early_stopping_patience:
                    raise ContractViolationError(
                        f"Early stopping already reached (epochs_no_improve={self.epochs_no_improve} >= "
                        f"patience={self.train_config.early_stopping_patience}); refusing to consume authorization or train."
                    )

                self._validate_source_best_checkpoint(
                    best_snap,
                    expected_sha256=src_best_sha,
                    expected_fingerprints=fingerprints,
                    expected_source_config_sha256=auth_meta["resolved_runtime_config_sha256"],
                )

                ckpt_dir, out_dir = self._prepare_isolated_resume_directories(
                    source_last_ckpt=src_last_path,
                    source_best_ckpt=src_best_path,
                    last_snapshot_path=last_snap,
                    best_snapshot_path=best_snap,
                    src_last_sha=src_last_sha,
                    src_best_sha=src_best_sha,
                )

            hist_status = self._summarize_restored_history(self.history, int(self.start_epoch))

            self.source_authorization_id = auth_meta["authorization_id"]
            self.run_id = resume_run_id or auth_meta["authorization_id"]
            self.resume_provenance = {
                "original_task_id": "task-41641",
                "original_experiment_id": self.train_config.experiment_id,
                "resume_run_id": self.run_id,
                "source_last_checkpoint_sha256": src_last_sha,
                "source_best_checkpoint_sha256": src_best_sha,
                "original_authorization_id": original_authorization_id,
                "new_authorization_id": self.source_authorization_id,
                "start_epoch": int(self.start_epoch) + 1,
                "max_epochs": int(self.train_config.epochs),
                "initial_global_step": int(self.global_step),
                "initial_best_epoch": self.best_epoch,
                "initial_best_val_loss": float(self.best_val_loss),
                "resume_compatibility_sha256": self.resume_compatibility_sha256,
                "historical_loss_records_status": hist_status,
            }
            if auth_artifact_path is not None:
                mark_authorization_v2_consumed(
                    auth_artifact_path,
                    expected_spec_sha256=auth_meta["spec_sha256"],
                    expected_integrity_sha256=auth_meta["integrity_sha256"],
                )
                consumed_art = json.loads(Path(auth_artifact_path).read_text(encoding="utf-8"))
                consumed_at_utc = consumed_art.get("consumed_at_utc")
        else:
            if (self._is_exp3a_config() or self._is_exp3b_config()) and initialize_from is None:
                raise ContractViolationError(
                    "Experiment 3A/3B requires explicit frozen parent checkpoint initialization (--initialize-from); "
                    "random constructor initialization is forbidden."
                )
            auth_meta = self.assert_training_authorized(
                auth_artifact_path=auth_artifact_path,
                entry_point=entry_point,
            )
            train_ds, val_ds, audit_loader, fingerprints = self.load_verified_datasets()
            if self.train_config.objective_version == "v2":
                self.prepare_v2_statistics(
                    train_ds=train_ds,
                    audit_loader=audit_loader,
                    val_sample_ids=[ep.sample_id for ep in val_ds.episodes],
                )
            if initialize_from is not None:
                self.verified_parent_checkpoint_sha256 = self.initialize_from_parent_checkpoint(initialize_from)
            elif resume_from is not None:
                self.load_checkpoint(resume_from, expected_fingerprints=fingerprints)

            self.source_authorization_id = auth_meta.get("authorization_id") if auth_meta else None
            self.run_id = self.train_config.experiment_id
            ckpt_dir = self._resolve_path(self.train_config.checkpoint_dir)
            out_dir = self._resolve_path(self.train_config.output_dir)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            if auth_meta is not None and auth_artifact_path is not None:
                if self.train_config.objective_version == "v2":
                    mark_authorization_v2_consumed(
                        auth_artifact_path,
                        expected_spec_sha256=auth_meta["spec_sha256"],
                        expected_integrity_sha256=auth_meta["integrity_sha256"],
                    )
                    consumed_art = json.loads(Path(auth_artifact_path).read_text(encoding="utf-8"))
                    consumed_at_utc = consumed_art.get("consumed_at_utc")
                else:
                    mark_authorization_consumed(auth_artifact_path)

        best_ckpt_path = ckpt_dir / "best.pt"
        last_ckpt_path = ckpt_dir / "last.pt"

        for epoch in range(self.start_epoch, self.train_config.epochs):
            self.model.train()
            if self.train_config.task_sampling_strategy in ("oversample_smaller", "undersample_larger"):
                train_batches, _ = build_task_balanced_batches(
                    train_ds,
                    batch_size=self.train_config.batch_size,
                    seed=self.train_config.seed + epoch,
                    strategy=self.train_config.task_sampling_strategy,
                    val_sample_ids=[ep.sample_id for ep in val_ds.episodes],
                )
            else:
                train_batches = interleave_task_batches(
                    train_ds, batch_size=self.train_config.batch_size, seed=self.train_config.seed + epoch, shuffle=True
                )
            lr_used_this_epoch = float(self.optimizer.param_groups[0]["lr"])
            train_loss_sum = 0.0
            for batch in train_batches:
                mi, st = split_batch_inputs_and_targets(batch)
                at = audit_loader.get_batch_targets(
                    batch["sample_ids"], batch["anchor_steps"], st["future_mask"], horizon=self.arch_config.max_future_horizon
                )
                self.optimizer.zero_grad(set_to_none=True)
                outputs = self.model(**_move_dict_tensors(mi, self.device))
                losses = self._compute_losses(task=batch["task"], outputs=outputs, sim_targets=st, audit_targets=at)
                loss_total = losses["loss_total"]
                if not torch.isfinite(loss_total):
                    raise ContractViolationError(f"Non-finite training loss at epoch={epoch}, step={self.global_step}")
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_config.grad_clip_norm)
                self.optimizer.step()
                self.global_step += 1
                train_loss_sum += float(loss_total.item())

            self.scheduler.step()
            lr_for_next_epoch = float(self.optimizer.param_groups[0]["lr"])
            train_loss_avg = train_loss_sum / max(1, len(train_batches))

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
                    losses = self._compute_losses(task=batch["task"], outputs=outputs, sim_targets=st, audit_targets=at)
                    val_loss_sum += float(losses["loss_total"].item())
            val_loss_avg = val_loss_sum / max(1, len(val_batches))

            self.history.append(
                {
                    "epoch": epoch + 1,
                    "lr": lr_used_this_epoch,
                    "lr_used_this_epoch": lr_used_this_epoch,
                    "lr_for_next_epoch": lr_for_next_epoch,
                    "optimizer_type": "AdamW",
                    "weight_decay": float(self.train_config.weight_decay),
                    "num_param_groups": len(self.optimizer.param_groups),
                    "optimizer_state_reused": bool(resume_from is not None),
                    "scheduler_type": type(self.scheduler).__name__,
                    "config_sha256": self.config_sha256,
                    "train_loss": train_loss_avg,
                    "val_loss": val_loss_avg,
                }
            )
            if val_loss_avg < self.best_val_loss:
                self.best_val_loss = val_loss_avg
                self.best_epoch = epoch + 1
                self.epochs_no_improve = 0
                self.save_checkpoint(best_ckpt_path, epoch=epoch + 1, fingerprints=fingerprints, val_loss=val_loss_avg)
            else:
                self.epochs_no_improve += 1

            self.save_checkpoint(last_ckpt_path, epoch=epoch + 1, fingerprints=fingerprints, val_loss=val_loss_avg)
            if self.epochs_no_improve >= self.train_config.early_stopping_patience:
                break

        best_eval = self._evaluate_best_checkpoint_on_val(
            best_ckpt_path=best_ckpt_path,
            val_ds=val_ds,
            audit_loader=audit_loader,
            fingerprints=fingerprints,
        )
        report = {
            "experiment_id": self.train_config.experiment_id,
            "run_id": self.run_id,
            "config_sha256": self.config_sha256,
            "resume_compatibility_sha256": self.resume_compatibility_sha256,
            "device": str(self.device),
            "output_dir": str(out_dir),
            "checkpoint_dir": str(ckpt_dir),
            "authorization_consumed_at_utc": consumed_at_utc,
            "resume_provenance": self.resume_provenance,
            "fingerprints": fingerprints,
            "last_checkpoint_path": str(last_ckpt_path),
            "optimizer_and_scheduler_summary": {
                "optimizer_type": "AdamW",
                "num_param_groups": len(self.optimizer.param_groups),
                "weight_decay": float(self.train_config.weight_decay),
                "initial_learning_rate": (
                    float(self.train_config.initial_learning_rate)
                    if self.train_config.initial_learning_rate is not None
                    else float(self.train_config.learning_rate) * 0.1
                ),
                "peak_learning_rate": float(self.train_config.learning_rate),
                "min_learning_rate": float(self.train_config.min_learning_rate),
                "warmup_epochs": int(self.train_config.warmup_epochs),
                "scheduler_type": type(self.scheduler).__name__,
                "optimizer_state_reused": bool(resume_from is not None),
                "scheduler_state": self.scheduler.state_dict(),
                "config_sha256": self.config_sha256,
            },
            "history": self.history,
            **best_eval,
        }
        (out_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
