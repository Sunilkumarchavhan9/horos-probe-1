"""Versioned candidate multi-objective loss (v2) for HCTT-256 Experiment 2.

Addresses first-run scientific findings without altering v1 (`losses.py`):
1. Workstream A (Dynamics stability): Separates state and wrench losses, applies
   train-only per-channel standardization, enforces justified log-variance bounds
   [-4.0, 4.0] plus a zero-mean normalized Gaussian prior to prevent -10 collapse,
   and supports deterministic ablation (`deterministic_mode=True`).
2. Workstream B (Task-balanced multi-objective): Normalizes per-task dynamics
   residuals using train-only statistics and emits a full component breakdown
   (raw, normalized, weight, weighted_contribution).
3. Workstream C (Friction & mass sys-ID): Normalizes targets using train-only
   stats and masks out supervision when target variance is insufficient (e.g.
   constant 0.35 kg mass in peg_in_hole) to prevent task-identity shortcuts.
4. Workstream D (Contact-mode classification): Applies train-only capped
   effective-number class weights over the 5 supported operational modes (0..4)
   with safe zero-support handling.
5. Workstream E (Uncertainty & trust): Supervises `epistemic_trust_head` via
   non-privileged stop-gradient residual targets `exp(-norm_err_1)` and aligns
   predictive uncertainty magnitude with detached normalized step-1 error.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .contracts import ContractViolationError, LOCKED_HCTT_CONFIG


ALLOWED_STATS_SOURCE_SPLITS = ("train",)


def _assert_train_only_source_split(source_split: str) -> None:
    if source_split not in ALLOWED_STATS_SOURCE_SPLITS:
        raise ContractViolationError(
            f"Normalization/class-weight statistics must originate strictly from 'train' split, got {source_split!r}"
        )


@dataclass(frozen=True)
class HCTTObjectiveV2Config:
    """Versioned candidate objective configuration for HCTT-256 Experiment 2."""

    objective_version: str = "hctt256_objective_v2.0"
    objective_authorized_for_training: bool = False
    num_operational_modes: int = LOCKED_HCTT_CONFIG.num_operational_modes
    focal_gamma: float = 2.0

    # Balanced objective weights (applied to train-normalized losses)
    weight_state_dynamics: float = 0.50
    weight_wrench_dynamics: float = 0.50
    weight_mode_focal: float = 1.00
    weight_sys_id: float = 1.00
    weight_uncertainty: float = 0.25
    weight_distill: float = 0.0

    # Variance bounds and prior in standardized units
    min_state_logvar: float = -4.0
    max_state_logvar: float = 4.0
    min_wrench_logvar: float = -4.0
    max_wrench_logvar: float = 4.0
    logvar_prior_mean: float = 0.0
    logvar_prior_weight: float = 0.05
    nll_weight: float = 0.50
    mse_weight: float = 1.00
    deterministic_mode: bool = False

    # Train-only class weighting & sys-ID variance gate
    class_weight_strategy: str = "effective_number"
    class_weight_beta: float = 0.999
    class_weight_cap: float = 10.0
    min_target_std_for_supervision: float = 1e-4
    trust_error_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.min_state_logvar >= self.max_state_logvar:
            raise ContractViolationError("min_state_logvar must be < max_state_logvar")
        if self.min_wrench_logvar >= self.max_wrench_logvar:
            raise ContractViolationError("min_wrench_logvar must be < max_wrench_logvar")
        if self.class_weight_cap < 1.0:
            raise ContractViolationError("class_weight_cap must be >= 1.0")
        if not (0.0 < self.class_weight_beta < 1.0):
            raise ContractViolationError("class_weight_beta must lie in (0, 1)")
        if self.min_target_std_for_supervision <= 0.0:
            raise ContractViolationError("min_target_std_for_supervision must be > 0")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def config_sha256(self) -> str:
        serialized = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()


@dataclass(frozen=True)
class TaskChannelStats:
    """Train-only per-task normalization statistics for states, wrenches, mu, and mass."""

    task: str
    source_split: str
    state_mean: Tuple[float, ...]
    state_std: Tuple[float, ...]
    wrench_mean: Tuple[float, ...]
    wrench_std: Tuple[float, ...]
    mu_mean: float
    mu_std: float
    mass_mean: float
    mass_std: float
    mu_variance_sufficient: bool
    mass_variance_sufficient: bool

    def __post_init__(self) -> None:
        _assert_train_only_source_split(self.source_split)
        if len(self.state_mean) != len(self.state_std) or len(self.state_mean) == 0:
            raise ContractViolationError("state_mean and state_std must have matching non-zero length")
        if len(self.wrench_mean) != len(self.wrench_std) or len(self.wrench_mean) == 0:
            raise ContractViolationError("wrench_mean and wrench_std must have matching non-zero length")
        if any(s <= 0.0 or not np.isfinite(s) for s in self.state_std):
            raise ContractViolationError("state_std entries must be finite and > 0")
        if any(s <= 0.0 or not np.isfinite(s) for s in self.wrench_std):
            raise ContractViolationError("wrench_std entries must be finite and > 0")
        if self.mu_std <= 0.0 or self.mass_std <= 0.0:
            raise ContractViolationError("mu_std and mass_std must be > 0 (clamped floor)")


@dataclass(frozen=True)
class TrainOnlyNormalizationStats:
    """Container of per-task train-only normalization statistics."""

    source_split: str
    by_task: Dict[str, TaskChannelStats]

    def __post_init__(self) -> None:
        _assert_train_only_source_split(self.source_split)
        for t_name, stats in self.by_task.items():
            if stats.task != t_name or stats.source_split != self.source_split:
                raise ContractViolationError(f"Mismatched TaskChannelStats for task '{t_name}'")


def compute_train_only_task_stats(
    *,
    task: str,
    source_split: str,
    states: np.ndarray,
    wrenches: np.ndarray,
    mu_values: np.ndarray,
    mass_values: np.ndarray,
    min_channel_std: float = 1e-3,
    min_target_std_for_supervision: float = 1e-4,
) -> TaskChannelStats:
    """Computes train-only channel statistics from arrays (never val/calib/test)."""
    _assert_train_only_source_split(source_split)
    st = np.asarray(states, dtype=np.float64)
    wr = np.asarray(wrenches, dtype=np.float64)
    mu = np.asarray(mu_values, dtype=np.float64).reshape(-1)
    ms = np.asarray(mass_values, dtype=np.float64).reshape(-1)

    st_flat = st.reshape(-1, st.shape[-1])
    wr_flat = wr.reshape(-1, wr.shape[-1])

    st_mean = np.mean(st_flat, axis=0)
    st_std = np.maximum(np.std(st_flat, axis=0), min_channel_std)
    wr_mean = np.mean(wr_flat, axis=0)
    wr_std = np.maximum(np.std(wr_flat, axis=0), min_channel_std)

    raw_mu_std = float(np.std(mu))
    raw_mass_std = float(np.std(ms))

    return TaskChannelStats(
        task=task,
        source_split=source_split,
        state_mean=tuple(float(x) for x in st_mean.tolist()),
        state_std=tuple(float(x) for x in st_std.tolist()),
        wrench_mean=tuple(float(x) for x in wr_mean.tolist()),
        wrench_std=tuple(float(x) for x in wr_std.tolist()),
        mu_mean=float(np.mean(mu)),
        mu_std=max(raw_mu_std, min_channel_std),
        mass_mean=float(np.mean(ms)),
        mass_std=max(raw_mass_std, min_channel_std),
        mu_variance_sufficient=(raw_mu_std >= min_target_std_for_supervision),
        mass_variance_sufficient=(raw_mass_std >= min_target_std_for_supervision),
    )


def compute_train_only_class_weights(
    class_counts: Sequence[int],
    *,
    source_split: str,
    strategy: str = "effective_number",
    beta: float = 0.999,
    cap: float = 10.0,
) -> torch.Tensor:
    """Computes capped class weights from training-split counts only (safe for zero-support)."""
    _assert_train_only_source_split(source_split)
    counts = np.asarray(class_counts, dtype=np.float64)
    if counts.ndim != 1 or counts.size == 0:
        raise ContractViolationError("class_counts must be a non-empty 1D sequence")
    if np.any(counts < 0):
        raise ContractViolationError("class_counts cannot contain negative values")

    weights = np.zeros_like(counts, dtype=np.float64)
    present = counts > 0
    if not np.any(present):
        return torch.zeros(counts.size, dtype=torch.float32)

    if strategy == "effective_number":
        eff_num = 1.0 - np.power(beta, counts[present])
        raw = (1.0 - beta) / np.maximum(eff_num, 1e-12)
    elif strategy == "inverse_freq":
        raw = float(np.sum(counts[present])) / counts[present]
    elif strategy == "uniform":
        raw = np.ones(np.sum(present), dtype=np.float64)
    else:
        raise ContractViolationError(f"Unsupported class_weight_strategy: {strategy!r}")

    # Normalize present-class weights to mean 1.0, then cap, then re-normalize mean to 1.0
    raw = raw / np.mean(raw)
    raw = np.minimum(raw, cap)
    raw = raw / np.mean(raw)
    weights[present] = raw
    return torch.from_numpy(weights.astype(np.float32))


class HCTTMultiObjectiveLossV2(nn.Module):
    """Candidate v2 multi-objective loss with task-normalized channels and anti-collapse NLL."""

    def __init__(self, config: Optional[HCTTObjectiveV2Config] = None) -> None:
        super().__init__()
        self.config = config or HCTTObjectiveV2Config()

    def _compute_channel_dynamics_loss(
        self,
        *,
        pred: torch.Tensor,
        raw_logvar: torch.Tensor,
        target: torch.Tensor,
        future_mask: torch.Tensor,
        channel_std: Optional[torch.Tensor],
        min_logvar: float,
        max_logvar: float,
    ) -> Dict[str, torch.Tensor]:
        mask = future_mask.to(dtype=pred.dtype).unsqueeze(-1)
        valid_steps = torch.clamp(mask.sum(), min=1.0)
        dim = float(pred.shape[-1])

        diff = pred - target
        raw_mse = ((diff ** 2) * mask).sum() / (valid_steps * dim)

        if channel_std is not None:
            std = channel_std.to(device=pred.device, dtype=pred.dtype).view(1, 1, -1)
            norm_diff = diff / torch.clamp(std, min=1e-6)
        else:
            norm_diff = diff

        norm_sq_err = norm_diff ** 2
        norm_mse = (norm_sq_err * mask).sum() / (valid_steps * dim)

        if self.config.deterministic_mode:
            loss_total = self.config.mse_weight * norm_mse
            return {"raw": raw_mse, "normalized": norm_mse, "total": loss_total}

        logvar = torch.clamp(raw_logvar, min=min_logvar, max=max_logvar)
        var = torch.exp(logvar) + 1e-6
        nll = 0.5 * (norm_sq_err / var + logvar)
        nll_mean = (nll * mask).sum() / (valid_steps * dim)

        # Gaussian prior on logvar prevents variance collapse toward min_logvar
        logvar_prior = ((logvar - self.config.logvar_prior_mean) ** 2 * mask).sum() / (valid_steps * dim)

        total = (
            self.config.nll_weight * nll_mean
            + self.config.mse_weight * norm_mse
            + self.config.logvar_prior_weight * logvar_prior
        )
        return {"raw": raw_mse, "normalized": total, "total": total}

    def compute_mode_focal_loss(
        self,
        pred_mode_logits: torch.Tensor,
        target_modes: torch.Tensor,
        future_mask: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Masked 5-class focal cross-entropy with optional train-only class weights."""
        B, H_fut, M = pred_mode_logits.shape
        valid_mask = future_mask.bool() & (target_modes >= 0)
        zero = torch.zeros((), dtype=pred_mode_logits.dtype, device=pred_mode_logits.device)
        if not valid_mask.any():
            return {"raw": zero, "weighted": zero}

        flat_logits = pred_mode_logits[valid_mask]
        flat_targets = target_modes[valid_mask].long()
        if (flat_targets >= M).any() or (flat_targets < 0).any():
            bad = sorted(set(int(v) for v in flat_targets.unique().tolist()))
            raise ContractViolationError(f"target_modes contains IDs outside [0, {M - 1}]: {bad}")

        log_probs = F.log_softmax(flat_logits, dim=-1)
        probs = torch.exp(log_probs)
        target_log_p = log_probs.gather(dim=-1, index=flat_targets.unsqueeze(-1)).squeeze(-1)
        target_p = probs.gather(dim=-1, index=flat_targets.unsqueeze(-1)).squeeze(-1)
        focal = (1.0 - target_p).pow(self.config.focal_gamma)
        unweighted = -(focal * target_log_p)
        raw_mean = unweighted.mean()

        if class_weights is None:
            return {"raw": raw_mean, "weighted": raw_mean}

        cw = class_weights.to(device=flat_logits.device, dtype=flat_logits.dtype)
        if cw.shape != (M,):
            raise ContractViolationError(f"class_weights must have shape ({M},), got {tuple(cw.shape)}")
        sample_w = cw.gather(dim=0, index=flat_targets)
        denom = torch.clamp(sample_w.sum(), min=1e-6)
        weighted_mean = (unweighted * sample_w).sum() / denom
        return {"raw": raw_mean, "weighted": weighted_mean}

    def compute_sys_id_loss(
        self,
        *,
        pred_mu: torch.Tensor,
        target_mu: torch.Tensor,
        pred_mass: torch.Tensor,
        target_mass: torch.Tensor,
        task_stats: Optional[TaskChannelStats],
    ) -> Dict[str, Any]:
        """Normalized friction & mass regression gated on sufficient target variance."""
        t_mu = target_mu.to(dtype=pred_mu.dtype, device=pred_mu.device)
        t_mass = target_mass.to(dtype=pred_mass.dtype, device=pred_mass.device)

        mu_active = task_stats.mu_variance_sufficient if task_stats is not None else (float(t_mu.std().item()) >= self.config.min_target_std_for_supervision if t_mu.numel() > 1 else True)
        mass_active = task_stats.mass_variance_sufficient if task_stats is not None else (float(t_mass.std().item()) >= self.config.min_target_std_for_supervision if t_mass.numel() > 1 else True)

        mu_std = task_stats.mu_std if task_stats is not None else 1.0
        mass_std = task_stats.mass_std if task_stats is not None else 1.0

        zero = torch.zeros((), dtype=pred_mu.dtype, device=pred_mu.device)
        raw_mu = F.smooth_l1_loss(pred_mu, t_mu, beta=0.1)
        raw_mass = F.smooth_l1_loss(pred_mass, t_mass, beta=0.1)

        norm_mu = F.smooth_l1_loss(pred_mu / mu_std, t_mu / mu_std, beta=0.1) if mu_active else zero
        norm_mass = F.smooth_l1_loss(pred_mass / mass_std, t_mass / mass_std, beta=0.1) if mass_active else zero

        active_terms = int(mu_active) + int(mass_active)
        total = (norm_mu + norm_mass) / float(max(1, active_terms)) if active_terms > 0 else zero
        return {
            "raw_mu": raw_mu,
            "raw_mass": raw_mass,
            "norm_mu": norm_mu,
            "norm_mass": norm_mass,
            "mu_active": bool(mu_active),
            "mass_active": bool(mass_active),
            "total": total,
        }

    def compute_uncertainty_objective(
        self,
        *,
        pred_states: torch.Tensor,
        target_states: torch.Tensor,
        pred_uncertainty_total: torch.Tensor,
        pred_epistemic_trust_score: torch.Tensor,
        future_mask: torch.Tensor,
        state_std: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Error-aware uncertainty alignment + trust ranking using detached step-1 error."""
        valid_1 = future_mask[:, 0].to(dtype=pred_states.dtype)
        denom = torch.clamp(valid_1.sum(), min=1.0)

        diff_1 = pred_states[:, 0, :] - target_states[:, 0, :]
        if state_std is not None:
            std = state_std.to(device=pred_states.device, dtype=pred_states.dtype).view(1, -1)
            diff_1 = diff_1 / torch.clamp(std, min=1e-6)
        err_1 = torch.sqrt(torch.mean(diff_1 ** 2, dim=-1) + 1e-8).detach()

        unc_1 = pred_uncertainty_total[:, 0]
        l_unc = (F.smooth_l1_loss(unc_1, err_1, reduction="none", beta=0.25) * valid_1).sum() / denom

        trust_target = torch.exp(-self.config.trust_error_scale * err_1)
        l_trust = (F.mse_loss(pred_epistemic_trust_score, trust_target, reduction="none") * valid_1).sum() / denom
        return 0.5 * (l_unc + l_trust)

    def forward(
        self,
        *,
        task: str,
        outputs: Dict[str, torch.Tensor],
        sim_targets: Dict[str, torch.Tensor],
        audit_targets: Dict[str, Any],
        task_stats: Optional[TaskChannelStats] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        future_mask = sim_targets["future_mask"]
        st_std = torch.tensor(task_stats.state_std) if task_stats is not None else None
        wr_std = torch.tensor(task_stats.wrench_std) if task_stats is not None else None

        state_loss = self._compute_channel_dynamics_loss(
            pred=outputs["pred_next_states"],
            raw_logvar=outputs["pred_state_logvar"],
            target=sim_targets["target_next_states"],
            future_mask=future_mask,
            channel_std=st_std,
            min_logvar=self.config.min_state_logvar,
            max_logvar=self.config.max_state_logvar,
        )
        wrench_loss = self._compute_channel_dynamics_loss(
            pred=outputs["pred_next_wrenches"],
            raw_logvar=outputs["pred_wrench_logvar"],
            target=sim_targets["target_next_wrenches"],
            future_mask=future_mask,
            channel_std=wr_std,
            min_logvar=self.config.min_wrench_logvar,
            max_logvar=self.config.max_wrench_logvar,
        )
        mode_loss = self.compute_mode_focal_loss(
            pred_mode_logits=outputs["pred_mode_logits"],
            target_modes=audit_targets["target_modes"],
            future_mask=future_mask,
            class_weights=class_weights,
        )
        sys_id = self.compute_sys_id_loss(
            pred_mu=outputs["pred_friction_mu"],
            target_mu=audit_targets["target_mu"],
            pred_mass=outputs["pred_mass_kg"],
            target_mass=audit_targets["target_mass"],
            task_stats=task_stats,
        )
        unc_loss = self.compute_uncertainty_objective(
            pred_states=outputs["pred_next_states"],
            target_states=sim_targets["target_next_states"],
            pred_uncertainty_total=outputs["pred_uncertainty_total"],
            pred_epistemic_trust_score=outputs["pred_epistemic_trust_score"],
            future_mask=future_mask,
            state_std=st_std,
        )
        distill_loss = torch.zeros((), dtype=state_loss["total"].dtype, device=state_loss["total"].device)

        w_state = self.config.weight_state_dynamics * state_loss["total"]
        w_wrench = self.config.weight_wrench_dynamics * wrench_loss["total"]
        w_mode = self.config.weight_mode_focal * mode_loss["weighted"]
        w_sys = self.config.weight_sys_id * sys_id["total"]
        w_unc = self.config.weight_uncertainty * unc_loss
        w_dist = self.config.weight_distill * distill_loss

        loss_total = w_state + w_wrench + w_mode + w_sys + w_unc + w_dist

        breakdown = {
            "task": task,
            "components": {
                "state_dynamics": {
                    "raw_loss": float(state_loss["raw"].item()),
                    "normalized_loss": float(state_loss["normalized"].item()),
                    "weight": self.config.weight_state_dynamics,
                    "weighted_contribution": float(w_state.item()),
                },
                "wrench_dynamics": {
                    "raw_loss": float(wrench_loss["raw"].item()),
                    "normalized_loss": float(wrench_loss["normalized"].item()),
                    "weight": self.config.weight_wrench_dynamics,
                    "weighted_contribution": float(w_wrench.item()),
                },
                "mode_focal": {
                    "raw_loss": float(mode_loss["raw"].item()),
                    "normalized_loss": float(mode_loss["weighted"].item()),
                    "weight": self.config.weight_mode_focal,
                    "weighted_contribution": float(w_mode.item()),
                },
                "sys_id": {
                    "raw_loss": float((sys_id["raw_mu"] + sys_id["raw_mass"]).item()),
                    "normalized_loss": float(sys_id["total"].item()),
                    "weight": self.config.weight_sys_id,
                    "weighted_contribution": float(w_sys.item()),
                    "mu_active": sys_id["mu_active"],
                    "mass_active": sys_id["mass_active"],
                },
                "uncertainty_trust": {
                    "raw_loss": float(unc_loss.item()),
                    "normalized_loss": float(unc_loss.item()),
                    "weight": self.config.weight_uncertainty,
                    "weighted_contribution": float(w_unc.item()),
                },
                "distill": {
                    "raw_loss": 0.0,
                    "normalized_loss": 0.0,
                    "weight": self.config.weight_distill,
                    "weighted_contribution": 0.0,
                },
            },
            "total_loss": float(loss_total.item()),
        }

        return {
            "loss_total": loss_total,
            "l_state_dynamics": state_loss["total"],
            "l_wrench_dynamics": wrench_loss["total"],
            "l_mode_focal": mode_loss["weighted"],
            "l_sys_id": sys_id["total"],
            "l_uncertainty": unc_loss,
            "l_distill": distill_loss,
            "distillation_active": False,
            "component_breakdown": breakdown,
        }
