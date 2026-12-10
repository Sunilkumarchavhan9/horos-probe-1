"""Versioned candidate multi-objective loss (v2.1) for HCTT-256 Experiment 2.

Corrects mathematical, gradient, and provenance issues from v2.0 while leaving
HCTT-256 v1 (`losses.py` and `LOCKED_HCTT_CONFIG`) completely untouched:
- Workstream A: Uses raw log-variance head outputs (`raw_state_logvar`,
  `raw_wrench_logvar`) with bounded NLL evaluation plus a differentiable
  out-of-bounds quadratic recovery penalty so gradients never vanish at -10.
- Workstream B: Explicit Gaussian variance prior in standardized coordinates
  with exact analytical zero-residual optimum `v* = prior_mean - nll_weight / (4 * prior_weight)`
  (`-2.5` for `prior_mean=0.0`, `nll_weight=0.50`, `prior_weight=0.05`) and unit-residual
  optimum `v* = 0.0`.
- Workstream C: Dimensionally consistent likelihoods via
  `logvar_normalized = raw_logvar_physical - 2 * log(sigma_train)`.
- Workstream D: Separates `state_uncertainty`, `wrench_uncertainty`, and
  `prediction_reliability` (distinguished from epistemic uncertainty / OOD).
- Workstream F: Binds train-only statistics to `train_split_sha256`,
  `sample_ids_sha256`, dimensions, counts, and `stats_sha256`.
- Workstream G: Enforces `max(weights) <= cap` strictly via water-filling projection.
- Workstream H: Reports full 9-component breakdown with `active` & `valid_count`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .contracts import ContractViolationError, LOCKED_HCTT_CONFIG


ALLOWED_STATS_SOURCE_SPLITS = ("train",)
NORMALIZATION_SCHEMA_VERSION = "hctt256_train_only_norm_v1.1"


def _assert_train_only_source_split(source_split: str) -> None:
    if source_split not in ALLOWED_STATS_SOURCE_SPLITS:
        raise ContractViolationError(
            f"Normalization/class-weight statistics must originate strictly from 'train' split, got {source_split!r}"
        )


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


@dataclass(frozen=True)
class HCTTObjectiveV2Config:
    """Versioned candidate objective configuration for HCTT-256 Experiment 2."""

    objective_version: str = "hctt256_objective_v2.1"
    objective_authorized_for_training: bool = False
    num_operational_modes: int = LOCKED_HCTT_CONFIG.num_operational_modes
    focal_gamma: float = 2.0

    # Balanced objective weights (applied to train-normalized losses)
    weight_state_dynamics: float = 0.50
    weight_wrench_dynamics: float = 0.50
    weight_mode_focal: float = 1.00
    weight_sys_id_friction: float = 0.50
    weight_sys_id_mass: float = 0.50
    weight_state_uncertainty: float = 0.10
    weight_wrench_uncertainty: float = 0.10
    weight_prediction_reliability: float = 0.10
    weight_distill: float = 0.0

    # Variance bounds, prior, and OOB recovery penalty in standardized coordinates
    min_norm_logvar: float = -4.0
    max_norm_logvar: float = 4.0
    logvar_prior_mean: float = 0.0
    logvar_prior_weight: float = 0.05
    logvar_oob_penalty_weight: float = 0.25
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
        if self.min_norm_logvar >= self.max_norm_logvar:
            raise ContractViolationError("min_norm_logvar must be < max_norm_logvar")
        if self.logvar_prior_weight < 0.0 or self.logvar_oob_penalty_weight < 0.0:
            raise ContractViolationError("logvar prior and OOB penalty weights must be >= 0")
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
        return _canonical_sha256(self.to_dict())


@dataclass(frozen=True)
class TaskChannelStats:
    """Train-only per-task normalization statistics bound to split & sample-ID provenance."""

    task: str
    source_split: str
    train_split_sha256: str
    sample_ids_sha256: str
    num_episodes: int
    num_timesteps: int
    state_dim: int
    wrench_dim: int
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
    schema_version: str = NORMALIZATION_SCHEMA_VERSION
    effective_state_scales: Optional[Tuple[float, ...]] = None
    group_reference_stds: Optional[Dict[str, float]] = None
    scaling_policy_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        _assert_train_only_source_split(self.source_split)
        if not self.train_split_sha256.strip() or not self.sample_ids_sha256.strip():
            raise ContractViolationError("train_split_sha256 and sample_ids_sha256 must be non-empty")
        if self.num_episodes < 1 or self.num_timesteps < 1:
            raise ContractViolationError("num_episodes and num_timesteps must be >= 1")
        if len(self.state_mean) != self.state_dim or len(self.state_std) != self.state_dim or self.state_dim < 1:
            raise ContractViolationError(f"state_mean/std length must match state_dim={self.state_dim}")
        if len(self.wrench_mean) != self.wrench_dim or len(self.wrench_std) != self.wrench_dim or self.wrench_dim < 1:
            raise ContractViolationError(f"wrench_mean/std length must match wrench_dim={self.wrench_dim}")
        if any(s <= 0.0 or not np.isfinite(s) for s in self.state_std) or any(not np.isfinite(m) for m in self.state_mean):
            raise ContractViolationError("state_mean/std must be finite and std > 0")
        if any(s <= 0.0 or not np.isfinite(s) for s in self.wrench_std) or any(not np.isfinite(m) for m in self.wrench_mean):
            raise ContractViolationError("wrench_mean/std must be finite and std > 0")
        if self.mu_std <= 0.0 or not np.isfinite(self.mu_std) or not np.isfinite(self.mu_mean):
            raise ContractViolationError("mu_mean/std must be finite and std > 0")
        if self.mass_std <= 0.0 or not np.isfinite(self.mass_std) or not np.isfinite(self.mass_mean):
            raise ContractViolationError("mass_mean/std must be finite and std > 0")
        if self.effective_state_scales is not None:
            if len(self.effective_state_scales) != self.state_dim:
                raise ContractViolationError(
                    f"effective_state_scales length must match state_dim={self.state_dim}"
                )
            if any(s <= 0.0 or not np.isfinite(s) for s in self.effective_state_scales):
                raise ContractViolationError("effective_state_scales must be strictly positive and finite")

    @property
    def stats_sha256(self) -> str:
        d = asdict(self)
        if self.effective_state_scales is None:
            d.pop("effective_state_scales", None)
            d.pop("group_reference_stds", None)
            d.pop("scaling_policy_sha256", None)
        return _canonical_sha256(d)


@dataclass(frozen=True)
class TrainOnlyNormalizationStats:
    """Container of per-task train-only normalization statistics with provenance digest."""

    source_split: str
    train_split_sha256: str
    sample_ids_sha256: str
    by_task: Dict[str, TaskChannelStats]
    schema_version: str = NORMALIZATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _assert_train_only_source_split(self.source_split)
        if not self.by_task:
            raise ContractViolationError("by_task cannot be empty")
        for t_name, stats in self.by_task.items():
            if stats.task != t_name or stats.source_split != self.source_split:
                raise ContractViolationError(f"Mismatched TaskChannelStats for task '{t_name}'")
            if stats.train_split_sha256 != self.train_split_sha256:
                raise ContractViolationError(f"train_split_sha256 mismatch in stats for '{t_name}'")

    @property
    def stats_sha256(self) -> str:
        return _canonical_sha256(
            {
                "schema_version": self.schema_version,
                "source_split": self.source_split,
                "train_split_sha256": self.train_split_sha256,
                "sample_ids_sha256": self.sample_ids_sha256,
                "by_task": {k: v.stats_sha256 for k, v in sorted(self.by_task.items())},
            }
        )


def compute_bounded_relative_group_scales(
    raw_state_std: Sequence[float],
    *,
    state_dim: int,
    physical_groups: Dict[str, Sequence[int]],
    active_std_eps: float = 1e-9,
    lower_ratio: float = 0.25,
    upper_ratio: float = 4.0,
) -> Tuple[Tuple[float, ...], Dict[str, float]]:
    """Computes unit-invariant bounded relative scales per physical-unit group from train-only stds."""
    if state_dim < 1 or len(raw_state_std) != state_dim:
        raise ContractViolationError(f"raw_state_std length must match state_dim={state_dim}")
    if not isinstance(physical_groups, dict) or not physical_groups:
        raise ContractViolationError("physical_groups must be a non-empty mapping")
    if not np.isfinite(active_std_eps) or active_std_eps <= 0.0:
        raise ContractViolationError(f"active_std_eps must be finite and > 0, got {active_std_eps!r}")
    if (
        not np.isfinite(lower_ratio)
        or not np.isfinite(upper_ratio)
        or lower_ratio <= 0.0
        or lower_ratio > 1.0
        or upper_ratio < 1.0
    ):
        raise ContractViolationError(
            f"Invalid ratio bounds: lower_ratio={lower_ratio!r}, upper_ratio={upper_ratio!r}"
        )

    stds = np.asarray(raw_state_std, dtype=np.float64)
    if not np.all(np.isfinite(stds)) or np.any(stds < 0.0):
        raise ContractViolationError("raw_state_std must be finite and non-negative")

    seen_indices: set[int] = set()
    effective = np.empty(state_dim, dtype=np.float64)
    group_refs: Dict[str, float] = {}

    for group_name, indices in physical_groups.items():
        if not isinstance(indices, (list, tuple)) or len(indices) == 0:
            raise ContractViolationError(f"Physical group '{group_name}' must be a non-empty index list")
        group_idx_list: List[int] = []
        for idx in indices:
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= state_dim:
                raise ContractViolationError(
                    f"Invalid channel index {idx!r} in group '{group_name}' for state_dim={state_dim}"
                )
            if idx in seen_indices:
                raise ContractViolationError(
                    f"Duplicate channel index {idx} in physical_groups (group '{group_name}')"
                )
            seen_indices.add(idx)
            group_idx_list.append(idx)

        group_stds = stds[group_idx_list]
        active = group_stds[group_stds > active_std_eps]
        if active.size == 0:
            raise ContractViolationError(
                f"All-static physical group '{group_name}' has zero active training channels (> {active_std_eps})"
            )
        ref_std = float(np.median(active))
        if not np.isfinite(ref_std) or ref_std <= 0.0:
            raise ContractViolationError(f"Invalid group reference std for '{group_name}': {ref_std!r}")
        group_refs[str(group_name)] = ref_std

        for idx in group_idx_list:
            rel = float(stds[idx]) / ref_std
            eff = ref_std * float(np.clip(rel, lower_ratio, upper_ratio))
            if not np.isfinite(eff) or eff <= 0.0:
                raise ContractViolationError(f"Invalid effective scale {eff!r} at channel {idx}")
            effective[idx] = eff

    missing = set(range(state_dim)) - seen_indices
    if missing:
        raise ContractViolationError(f"physical_groups omitted state channel indices: {sorted(missing)}")

    return tuple(float(x) for x in effective.tolist()), group_refs


def compute_train_only_task_stats(
    *,
    task: str,
    source_split: str,
    train_split_sha256: str,
    sample_ids: Sequence[str],
    states: np.ndarray,
    wrenches: np.ndarray,
    mu_values: np.ndarray,
    mass_values: np.ndarray,
    min_channel_std: float = 1e-3,
    min_target_std_for_supervision: float = 1e-4,
    state_channel_scaling_policy: Optional[Dict[str, Any]] = None,
    schema_version: str = NORMALIZATION_SCHEMA_VERSION,
) -> TaskChannelStats:
    """Computes train-only channel statistics bound to split SHA-256 and sample IDs."""
    _assert_train_only_source_split(source_split)
    if not sample_ids:
        raise ContractViolationError("sample_ids cannot be empty")
    sids_sha = hashlib.sha256(json.dumps(sorted(str(s) for s in sample_ids)).encode("utf-8")).hexdigest()

    st = np.asarray(states, dtype=np.float64)
    wr = np.asarray(wrenches, dtype=np.float64)
    mu = np.asarray(mu_values, dtype=np.float64).reshape(-1)
    ms = np.asarray(mass_values, dtype=np.float64).reshape(-1)
    if st.size == 0 or wr.size == 0 or mu.size == 0 or ms.size == 0:
        raise ContractViolationError("Cannot compute statistics from empty arrays")
    if not (np.all(np.isfinite(st)) and np.all(np.isfinite(wr)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(ms))):
        raise ContractViolationError("Non-finite values in training arrays")

    st_flat = st.reshape(-1, st.shape[-1])
    wr_flat = wr.reshape(-1, wr.shape[-1])

    st_mean = np.mean(st_flat, axis=0)
    st_std_raw = np.std(st_flat, axis=0)
    st_std = np.maximum(st_std_raw, min_channel_std)
    wr_mean = np.mean(wr_flat, axis=0)
    wr_std = np.maximum(np.std(wr_flat, axis=0), min_channel_std)

    raw_mu_std = float(np.std(mu))
    raw_mass_std = float(np.std(ms))

    eff_state_scales: Optional[Tuple[float, ...]] = None
    group_refs: Optional[Dict[str, float]] = None
    policy_sha: Optional[str] = None
    if state_channel_scaling_policy is not None:
        strategy = state_channel_scaling_policy.get("strategy")
        if strategy != "bounded_relative_group_std":
            raise ContractViolationError(f"Unsupported state_channel_scaling_policy strategy: {strategy!r}")
        all_groups = state_channel_scaling_policy.get("physical_groups", {})
        if not isinstance(all_groups, dict) or task not in all_groups:
            raise ContractViolationError(f"state_channel_scaling_policy missing physical_groups for task '{task}'")
        eff_state_scales, group_refs = compute_bounded_relative_group_scales(
            st_std_raw.tolist(),
            state_dim=int(st_flat.shape[-1]),
            physical_groups=all_groups[task],
            active_std_eps=float(state_channel_scaling_policy.get("active_std_eps", 1e-9)),
            lower_ratio=float(state_channel_scaling_policy.get("lower_ratio", 0.25)),
            upper_ratio=float(state_channel_scaling_policy.get("upper_ratio", 4.0)),
        )
        policy_sha = _canonical_sha256(state_channel_scaling_policy)

    return TaskChannelStats(
        task=task,
        source_split=source_split,
        train_split_sha256=train_split_sha256,
        sample_ids_sha256=sids_sha,
        num_episodes=len(set(str(s) for s in sample_ids)),
        num_timesteps=int(st_flat.shape[0]),
        state_dim=int(st_flat.shape[-1]),
        wrench_dim=int(wr_flat.shape[-1]),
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
        schema_version=schema_version,
        effective_state_scales=eff_state_scales,
        group_reference_stds=group_refs,
        scaling_policy_sha256=policy_sha,
    )


def compute_train_only_class_weights(
    class_counts: Sequence[int],
    *,
    source_split: str,
    strategy: str = "effective_number",
    beta: float = 0.999,
    cap: float = 10.0,
) -> torch.Tensor:
    """Computes capped class weights from training counts only; guarantees max(weights) <= cap."""
    _assert_train_only_source_split(source_split)
    if cap < 1.0:
        raise ContractViolationError(f"cap must be >= 1.0, got {cap}")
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

    # Water-filling projection onto [0, cap] with mean == 1.0 across present classes
    w = raw / np.mean(raw)
    n_present = float(w.size)
    if cap * n_present < n_present - 1e-9:
        raise ContractViolationError(f"Infeasible class-weight cap {cap} for {int(n_present)} present classes")
    capped = np.zeros(w.shape, dtype=bool)
    for _ in range(w.size + 2):
        new_over = (~capped) & (w > cap)
        if not np.any(new_over):
            break
        capped |= new_over
        w[capped] = cap
        free = ~capped
        if not np.any(free):
            break
        rem = n_present - float(np.sum(w[capped]))
        free_sum = float(np.sum(w[free]))
        if free_sum <= 0.0 or rem < -1e-9:
            raise ContractViolationError("Class-weight water-filling redistribution became infeasible")
        w[free] *= max(0.0, rem) / free_sum

    w_f32 = np.minimum(np.clip(w, 0.0, cap).astype(np.float32), np.float32(cap))
    out = np.zeros(counts.size, dtype=np.float32)
    out[present] = w_f32
    return torch.from_numpy(out)


class HCTTMultiObjectiveLossV2(nn.Module):
    """Candidate v2.1 multi-objective loss with unit-consistent normalized likelihoods."""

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
        allow_unclamped_positive_scales: bool = False,
    ) -> Dict[str, Any]:
        mask = future_mask.to(dtype=pred.dtype).unsqueeze(-1)
        valid_steps = int(torch.clamp(future_mask.bool().sum(), min=0).item())
        denom_steps = torch.clamp(mask.sum(), min=1.0)
        dim = float(pred.shape[-1])

        diff = pred - target
        raw_mse = ((diff ** 2) * mask).sum() / (denom_steps * dim)

        if channel_std is not None:
            std_raw = channel_std.to(device=pred.device, dtype=pred.dtype).view(1, 1, -1)
            if allow_unclamped_positive_scales:
                if not bool(torch.all(torch.isfinite(std_raw)) and torch.all(std_raw > 0.0)):
                    raise ContractViolationError("Effective state scales must be strictly positive and finite")
                std = std_raw
            else:
                std = torch.clamp(std_raw, min=1e-6)
            norm_diff = diff / std
            # Transform physical log-variance into standardized coordinate system
            logvar_norm_raw = raw_logvar - 2.0 * torch.log(std)
        else:
            norm_diff = diff
            logvar_norm_raw = raw_logvar

        norm_sq_err = norm_diff ** 2
        norm_mse = (norm_sq_err * mask).sum() / (denom_steps * dim)

        if self.config.deterministic_mode:
            loss_total = self.config.mse_weight * norm_mse
            return {
                "raw": raw_mse,
                "normalized": loss_total,
                "total": loss_total,
                "norm_sq_err": norm_sq_err,
                "logvar_norm_safe": torch.zeros_like(logvar_norm_raw),
                "valid_steps": valid_steps,
            }

        vmin = self.config.min_norm_logvar
        vmax = self.config.max_norm_logvar
        logvar_safe = torch.clamp(logvar_norm_raw, min=vmin, max=vmax)
        var_safe = torch.exp(logvar_safe)
        nll = 0.5 * (norm_sq_err / var_safe + logvar_safe)
        nll_mean = (nll * mask).sum() / (denom_steps * dim)

        # Prior on standardized logvar (zero-res optimum v* = prior_mean - nll_weight / (4 * prior_weight))
        prior_term = ((logvar_safe - self.config.logvar_prior_mean) ** 2 * mask).sum() / (denom_steps * dim)

        # Differentiable recovery penalty on raw normalized logvar outside [vmin, vmax]
        oob_low = F.relu(vmin - logvar_norm_raw) ** 2
        oob_high = F.relu(logvar_norm_raw - vmax) ** 2
        oob_penalty = ((oob_low + oob_high) * mask).sum() / (denom_steps * dim)

        total = (
            self.config.nll_weight * nll_mean
            + self.config.mse_weight * norm_mse
            + self.config.logvar_prior_weight * prior_term
            + self.config.logvar_oob_penalty_weight * oob_penalty
        )
        return {
            "raw": raw_mse,
            "normalized": total,
            "total": total,
            "norm_sq_err": norm_sq_err,
            "logvar_norm_safe": logvar_safe,
            "valid_steps": valid_steps,
        }

    def compute_mode_focal_loss(
        self,
        pred_mode_logits: torch.Tensor,
        target_modes: torch.Tensor,
        future_mask: torch.Tensor,
        class_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        B, H_fut, M = pred_mode_logits.shape
        valid_mask = future_mask.bool() & (target_modes >= 0)
        valid_count = int(valid_mask.sum().item())
        zero = torch.zeros((), dtype=pred_mode_logits.dtype, device=pred_mode_logits.device)
        if valid_count == 0:
            return {"raw": zero, "weighted": zero, "valid_count": 0}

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
            return {"raw": raw_mean, "weighted": raw_mean, "valid_count": valid_count}

        cw = class_weights.to(device=flat_logits.device, dtype=flat_logits.dtype)
        if cw.shape != (M,):
            raise ContractViolationError(f"class_weights must have shape ({M},), got {tuple(cw.shape)}")
        sample_w = cw.gather(dim=0, index=flat_targets)
        denom = torch.clamp(sample_w.sum(), min=1e-6)
        weighted_mean = (unweighted * sample_w).sum() / denom
        return {"raw": raw_mean, "weighted": weighted_mean, "valid_count": valid_count}

    def compute_sys_id_loss(
        self,
        *,
        pred_mu: torch.Tensor,
        target_mu: torch.Tensor,
        pred_mass: torch.Tensor,
        target_mass: torch.Tensor,
        task_stats: Optional[TaskChannelStats],
    ) -> Dict[str, Any]:
        t_mu = target_mu.to(dtype=pred_mu.dtype, device=pred_mu.device)
        t_mass = target_mass.to(dtype=pred_mass.dtype, device=pred_mass.device)
        n_samples = int(t_mu.numel())

        mu_active = (
            task_stats.mu_variance_sufficient
            if task_stats is not None
            else (float(t_mu.std().item()) >= self.config.min_target_std_for_supervision if n_samples > 1 else True)
        )
        mass_active = (
            task_stats.mass_variance_sufficient
            if task_stats is not None
            else (float(t_mass.std().item()) >= self.config.min_target_std_for_supervision if n_samples > 1 else True)
        )

        mu_std = task_stats.mu_std if task_stats is not None else 1.0
        mass_std = task_stats.mass_std if task_stats is not None else 1.0
        zero = torch.zeros((), dtype=pred_mu.dtype, device=pred_mu.device)

        raw_mu = F.smooth_l1_loss(pred_mu, t_mu, beta=0.1)
        raw_mass = F.smooth_l1_loss(pred_mass, t_mass, beta=0.1)
        norm_mu = F.smooth_l1_loss(pred_mu / mu_std, t_mu / mu_std, beta=0.1) if mu_active else zero
        norm_mass = F.smooth_l1_loss(pred_mass / mass_std, t_mass / mass_std, beta=0.1) if mass_active else zero

        return {
            "raw_mu": raw_mu,
            "raw_mass": raw_mass,
            "norm_mu": norm_mu,
            "norm_mass": norm_mass,
            "mu_active": bool(mu_active),
            "mass_active": bool(mass_active),
            "valid_count": n_samples,
        }

    def compute_uncertainty_and_reliability(
        self,
        *,
        state_dyn: Dict[str, Any],
        wrench_dyn: Dict[str, Any],
        pred_epistemic_trust_score: torch.Tensor,
        future_mask: torch.Tensor,
    ) -> Dict[str, Any]:
        """Separate state uncertainty, wrench uncertainty, and prediction reliability targets."""
        mask_2d = future_mask.to(dtype=pred_epistemic_trust_score.dtype)
        denom_all = torch.clamp(mask_2d.sum(), min=1.0)
        valid_1 = future_mask[:, 0].to(dtype=pred_epistemic_trust_score.dtype)
        denom_1 = torch.clamp(valid_1.sum(), min=1.0)

        state_err = torch.sqrt(torch.mean(state_dyn["norm_sq_err"], dim=-1) + 1e-8).detach()
        wrench_err = torch.sqrt(torch.mean(wrench_dyn["norm_sq_err"], dim=-1) + 1e-8).detach()

        state_unc = torch.mean(torch.exp(0.5 * state_dyn["logvar_norm_safe"]), dim=-1)
        wrench_unc = torch.mean(torch.exp(0.5 * wrench_dyn["logvar_norm_safe"]), dim=-1)

        l_state_unc = (F.smooth_l1_loss(state_unc, state_err, reduction="none", beta=0.25) * mask_2d).sum() / denom_all
        l_wrench_unc = (F.smooth_l1_loss(wrench_unc, wrench_err, reduction="none", beta=0.25) * mask_2d).sum() / denom_all

        combined_err_1 = 0.5 * (state_err[:, 0] + wrench_err[:, 0])
        reliability_target = torch.exp(-self.config.trust_error_scale * combined_err_1)
        l_reliability = (F.mse_loss(pred_epistemic_trust_score, reliability_target, reduction="none") * valid_1).sum() / denom_1

        return {
            "state_uncertainty": l_state_unc,
            "wrench_uncertainty": l_wrench_unc,
            "prediction_reliability": l_reliability,
            "valid_steps": int(mask_2d.sum().item()),
            "valid_step1": int(valid_1.sum().item()),
        }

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
        use_eff_state = task_stats is not None and task_stats.effective_state_scales is not None
        st_std = (
            torch.tensor(task_stats.effective_state_scales if use_eff_state else task_stats.state_std)
            if task_stats is not None
            else None
        )
        wr_std = torch.tensor(task_stats.wrench_std) if task_stats is not None else None
        norm_fp = task_stats.stats_sha256 if task_stats is not None else "unnormalized"

        raw_state_lv = outputs["raw_state_logvar"] if "raw_state_logvar" in outputs else outputs["pred_state_logvar"]
        raw_wrench_lv = outputs["raw_wrench_logvar"] if "raw_wrench_logvar" in outputs else outputs["pred_wrench_logvar"]

        state_dyn = self._compute_channel_dynamics_loss(
            pred=outputs["pred_next_states"],
            raw_logvar=raw_state_lv,
            target=sim_targets["target_next_states"],
            future_mask=future_mask,
            channel_std=st_std,
            allow_unclamped_positive_scales=use_eff_state,
        )
        wrench_dyn = self._compute_channel_dynamics_loss(
            pred=outputs["pred_next_wrenches"],
            raw_logvar=raw_wrench_lv,
            target=sim_targets["target_next_wrenches"],
            future_mask=future_mask,
            channel_std=wr_std,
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
        unc = self.compute_uncertainty_and_reliability(
            state_dyn=state_dyn,
            wrench_dyn=wrench_dyn,
            pred_epistemic_trust_score=outputs["pred_epistemic_trust_score"],
            future_mask=future_mask,
        )
        distill_loss = torch.zeros((), dtype=state_dyn["total"].dtype, device=state_dyn["total"].device)

        w_state = self.config.weight_state_dynamics * state_dyn["total"]
        w_wrench = self.config.weight_wrench_dynamics * wrench_dyn["total"]
        w_mode = self.config.weight_mode_focal * mode_loss["weighted"]
        w_mu = self.config.weight_sys_id_friction * sys_id["norm_mu"]
        w_mass = self.config.weight_sys_id_mass * sys_id["norm_mass"]
        w_sunc = self.config.weight_state_uncertainty * unc["state_uncertainty"]
        w_wunc = self.config.weight_wrench_uncertainty * unc["wrench_uncertainty"]
        w_rel = self.config.weight_prediction_reliability * unc["prediction_reliability"]
        w_dist = self.config.weight_distill * distill_loss

        loss_total = w_state + w_wrench + w_mode + w_mu + w_mass + w_sunc + w_wunc + w_rel + w_dist

        components = {
            "state_dynamics": {
                "raw_loss": float(state_dyn["raw"].item()),
                "normalized_loss": float(state_dyn["normalized"].item()),
                "weight": self.config.weight_state_dynamics,
                "weighted_contribution": float(w_state.item()),
                "active": state_dyn["valid_steps"] > 0,
                "valid_count": state_dyn["valid_steps"],
                "normalization_fingerprint": norm_fp,
            },
            "wrench_dynamics": {
                "raw_loss": float(wrench_dyn["raw"].item()),
                "normalized_loss": float(wrench_dyn["normalized"].item()),
                "weight": self.config.weight_wrench_dynamics,
                "weighted_contribution": float(w_wrench.item()),
                "active": wrench_dyn["valid_steps"] > 0,
                "valid_count": wrench_dyn["valid_steps"],
                "normalization_fingerprint": norm_fp,
            },
            "mode_focal": {
                "raw_loss": float(mode_loss["raw"].item()),
                "normalized_loss": float(mode_loss["weighted"].item()),
                "weight": self.config.weight_mode_focal,
                "weighted_contribution": float(w_mode.item()),
                "active": mode_loss["valid_count"] > 0,
                "valid_count": mode_loss["valid_count"],
                "normalization_fingerprint": "train_class_weights" if class_weights is not None else "unweighted",
            },
            "sys_id_friction": {
                "raw_loss": float(sys_id["raw_mu"].item()),
                "normalized_loss": float(sys_id["norm_mu"].item()),
                "weight": self.config.weight_sys_id_friction,
                "weighted_contribution": float(w_mu.item()),
                "active": sys_id["mu_active"],
                "valid_count": sys_id["valid_count"],
                "normalization_fingerprint": norm_fp,
            },
            "sys_id_mass": {
                "raw_loss": float(sys_id["raw_mass"].item()),
                "normalized_loss": float(sys_id["norm_mass"].item()),
                "weight": self.config.weight_sys_id_mass,
                "weighted_contribution": float(w_mass.item()),
                "active": sys_id["mass_active"],
                "valid_count": sys_id["valid_count"],
                "normalization_fingerprint": norm_fp,
            },
            "state_uncertainty": {
                "raw_loss": float(unc["state_uncertainty"].item()),
                "normalized_loss": float(unc["state_uncertainty"].item()),
                "weight": self.config.weight_state_uncertainty,
                "weighted_contribution": float(w_sunc.item()),
                "active": unc["valid_steps"] > 0,
                "valid_count": unc["valid_steps"],
                "normalization_fingerprint": norm_fp,
            },
            "wrench_uncertainty": {
                "raw_loss": float(unc["wrench_uncertainty"].item()),
                "normalized_loss": float(unc["wrench_uncertainty"].item()),
                "weight": self.config.weight_wrench_uncertainty,
                "weighted_contribution": float(w_wunc.item()),
                "active": unc["valid_steps"] > 0,
                "valid_count": unc["valid_steps"],
                "normalization_fingerprint": norm_fp,
            },
            "prediction_reliability": {
                "raw_loss": float(unc["prediction_reliability"].item()),
                "normalized_loss": float(unc["prediction_reliability"].item()),
                "weight": self.config.weight_prediction_reliability,
                "weighted_contribution": float(w_rel.item()),
                "active": unc["valid_step1"] > 0,
                "valid_count": unc["valid_step1"],
                "normalization_fingerprint": norm_fp,
            },
            "distill": {
                "raw_loss": 0.0,
                "normalized_loss": 0.0,
                "weight": self.config.weight_distill,
                "weighted_contribution": 0.0,
                "active": False,
                "valid_count": 0,
                "normalization_fingerprint": "absent_teacher_representations",
            },
        }

        return {
            "loss_total": loss_total,
            "l_state_dynamics": state_dyn["total"],
            "l_wrench_dynamics": wrench_dyn["total"],
            "l_mode_focal": mode_loss["weighted"],
            "l_sys_id_friction": sys_id["norm_mu"],
            "l_sys_id_mass": sys_id["norm_mass"],
            "l_state_uncertainty": unc["state_uncertainty"],
            "l_wrench_uncertainty": unc["wrench_uncertainty"],
            "l_prediction_reliability": unc["prediction_reliability"],
            "l_distill": distill_loss,
            "distillation_active": False,
            "component_breakdown": {
                "task": task,
                "objective_version": self.config.objective_version,
                "components": components,
                "total_loss": float(loss_total.item()),
            },
        }
