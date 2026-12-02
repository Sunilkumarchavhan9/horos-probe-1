"""Episode-level stratified cluster bootstrap evaluation for operational-mode Macro-F1.

Implements the P63.5 statistical protocol:
- Primary resampling unit: entire episode (never individual timesteps).
- Predeclared strata: metadata-defined evaluation groups (never label-dependent).
- Estimator: aggregate 5x5 confusion matrix across resampled episodes -> per-class F1
  over fixed operational modes [0, 1, 2, 3, 4] -> unweighted macro_f1_all_5.
- Absent-class convention: zero-support classes are never omitted; when 2*TP + FP + FN == 0
  their F1 is 0.0 and zero-support classes are explicitly disclosed.
- Confidence bound: percentile bootstrap with configurable replicate count (default 10,000),
  deterministic seed, and documented linear quantile interpolation (LCB95 = 5th percentile).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .contracts import (
    ContractViolationError,
    OPERATIONAL_MODE_NAMES,
    SUPPORTED_OPERATIONAL_MODE_IDS,
)

OPERATIONAL_MODE_CLASS_IDS: Tuple[int, ...] = tuple(sorted(SUPPORTED_OPERATIONAL_MODE_IDS))
DEFAULT_BOOTSTRAP_REPLICATES: int = 10_000
DEFAULT_BOOTSTRAP_SEED: int = 42
PERCENTILE_METHOD: str = "linear"


def _validate_int_scalar(value: Any, name: str, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ContractViolationError(f"{name} must be an integer, got {type(value).__name__}")
    ival = int(value)
    if minimum is not None and ival < minimum:
        raise ContractViolationError(f"{name} must be >= {minimum}, got {ival}")
    return ival


def validate_mode_arrays(
    y_true: Any,
    y_pred: Any,
    context: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    """Validates 1D operational-mode target and prediction arrays against modes {0..4}."""
    prefix = f"{context}: " if context else ""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)

    if yt.ndim != 1 or yp.ndim != 1:
        raise ContractViolationError(
            f"{prefix}y_true and y_pred must be 1D arrays, got shapes {yt.shape} and {yp.shape}"
        )
    if len(yt) == 0 or len(yp) == 0:
        raise ContractViolationError(f"{prefix}y_true and y_pred must be non-empty")
    if len(yt) != len(yp):
        raise ContractViolationError(
            f"{prefix}misaligned prediction and target lengths: len(y_true)={len(yt)} != len(y_pred)={len(yp)}"
        )

    for arr_name, arr in (("y_true", yt), ("y_pred", yp)):
        if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.integer):
            raise ContractViolationError(
                f"{prefix}{arr_name} must have an integer dtype, got {arr.dtype}"
            )

    yt_i = yt.astype(np.int64, copy=False)
    yp_i = yp.astype(np.int64, copy=False)
    valid_set = set(OPERATIONAL_MODE_CLASS_IDS)

    bad_true = sorted(set(int(v) for v in np.unique(yt_i)) - valid_set)
    if bad_true:
        raise ContractViolationError(
            f"{prefix}invalid y_true operational-mode labels {bad_true}; expected subset of {list(OPERATIONAL_MODE_CLASS_IDS)}"
        )
    bad_pred = sorted(set(int(v) for v in np.unique(yp_i)) - valid_set)
    if bad_pred:
        raise ContractViolationError(
            f"{prefix}invalid y_pred operational-mode labels {bad_pred}; expected subset of {list(OPERATIONAL_MODE_CLASS_IDS)}"
        )

    return yt_i, yp_i


def compute_episode_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_ids: Sequence[int] = OPERATIONAL_MODE_CLASS_IDS,
) -> np.ndarray:
    """Computes a KxK integer confusion matrix for one episode."""
    yt, yp = validate_mode_arrays(y_true, y_pred)
    k = len(class_ids)
    if tuple(class_ids) == OPERATIONAL_MODE_CLASS_IDS and class_ids == (0, 1, 2, 3, 4):
        flat = yt * k + yp
        return np.bincount(flat, minlength=k * k).reshape(k, k).astype(np.int64)

    cm = np.zeros((k, k), dtype=np.int64)
    for r, c_true in enumerate(class_ids):
        mask_t = yt == c_true
        for c, c_pred in enumerate(class_ids):
            cm[r, c] = int(np.sum(mask_t & (yp == c_pred)))
    return cm


@dataclass(frozen=True)
class EpisodeClassificationRecord:
    """Immutable episode-level classification cluster with precomputed confusion matrix."""

    episode_id: str
    stratum: str
    y_true: np.ndarray
    y_pred: np.ndarray
    source_cluster_id: Optional[str] = None
    confusion_matrix: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.episode_id, str) or not self.episode_id.strip():
            raise ContractViolationError("episode_id must be a non-empty string")
        if not isinstance(self.stratum, str) or not self.stratum.strip():
            raise ContractViolationError(
                f"episode '{self.episode_id}' must have a non-empty stratum string"
            )
        if self.source_cluster_id is not None and (
            not isinstance(self.source_cluster_id, str) or not self.source_cluster_id.strip()
        ):
            raise ContractViolationError(
                f"episode '{self.episode_id}' has invalid source_cluster_id; must be a non-empty string or None"
            )
        yt, yp = validate_mode_arrays(
            self.y_true, self.y_pred, context=f"episode '{self.episode_id}'"
        )
        object.__setattr__(self, "y_true", yt)
        object.__setattr__(self, "y_pred", yp)
        cm = compute_episode_confusion_matrix(yt, yp)
        object.__setattr__(self, "confusion_matrix", cm)


def group_episodes_from_arrays(
    episode_ids: Sequence[str],
    strata: Sequence[str],
    y_true: Any,
    y_pred: Any,
) -> List[EpisodeClassificationRecord]:
    """Groups flat timestep arrays into validated EpisodeClassificationRecord clusters."""
    yt, yp = validate_mode_arrays(y_true, y_pred, context="flat_arrays")
    if len(episode_ids) != len(yt) or len(strata) != len(yt):
        raise ContractViolationError(
            f"episode_ids ({len(episode_ids)}), strata ({len(strata)}), y_true ({len(yt)}), "
            f"and y_pred ({len(yp)}) must all have identical lengths"
        )

    grouped_indices: Dict[str, List[int]] = {}
    ep_stratum: Dict[str, str] = {}
    for idx, (ep_id, strat) in enumerate(zip(episode_ids, strata)):
        if not isinstance(ep_id, str) or not ep_id.strip():
            raise ContractViolationError(f"Empty or non-string episode_id at timestep {idx}")
        if not isinstance(strat, str) or not strat.strip():
            raise ContractViolationError(
                f"Empty or non-string stratum for episode '{ep_id}' at timestep {idx}"
            )
        if ep_id in ep_stratum and ep_stratum[ep_id] != strat:
            raise ContractViolationError(
                f"Inconsistent strata for episode '{ep_id}': '{ep_stratum[ep_id]}' vs '{strat}'"
            )
        ep_stratum[ep_id] = strat
        grouped_indices.setdefault(ep_id, []).append(idx)

    records: List[EpisodeClassificationRecord] = []
    for ep_id, idxs in grouped_indices.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        records.append(
            EpisodeClassificationRecord(
                episode_id=ep_id,
                stratum=ep_stratum[ep_id],
                y_true=yt[idx_arr],
                y_pred=yp[idx_arr],
            )
        )
    return records


def validate_episode_records(
    records: Iterable[EpisodeClassificationRecord],
) -> List[EpisodeClassificationRecord]:
    """Validates a non-empty sequence of EpisodeClassificationRecord clusters."""
    if records is None:
        raise ContractViolationError("Cannot evaluate bootstrap confidence bounds on None")
    record_list = list(records)
    if not record_list:
        raise ContractViolationError("Cannot evaluate bootstrap confidence bounds on empty episode input")

    validated: List[EpisodeClassificationRecord] = []
    seen_ids = set()
    for rec in record_list:
        if not isinstance(rec, EpisodeClassificationRecord):
            raise ContractViolationError(
                f"Expected EpisodeClassificationRecord, got {type(rec).__name__}"
            )
        if rec.episode_id in seen_ids:
            raise ContractViolationError(f"Duplicate episode_id '{rec.episode_id}' in episode records")
        seen_ids.add(rec.episode_id)
        validated.append(rec)
    return validated


def validate_cluster_independence(
    records: Sequence[EpisodeClassificationRecord],
    require_source_cluster_id: bool = False,
) -> Dict[str, Any]:
    """Validates independence metadata (source_cluster_id) across episode records."""
    validated = validate_episode_records(records)
    present_flags = [rec.source_cluster_id is not None for rec in validated]

    if require_source_cluster_id and not all(present_flags):
        missing_eps = [rec.episode_id for rec in validated if rec.source_cluster_id is None]
        raise ContractViolationError(
            f"Missing required independence metadata (source_cluster_id) for episodes: {missing_eps[:5]}"
        )
    if any(present_flags) and not all(present_flags):
        raise ContractViolationError(
            "Partial source_cluster_id metadata: either all episodes or none must provide source_cluster_id"
        )
    if not any(present_flags):
        return {"independence_metadata_verified": False, "n_unique_source_clusters": None}

    cluster_to_eps: Dict[str, List[str]] = {}
    for rec in validated:
        assert rec.source_cluster_id is not None
        cluster_to_eps.setdefault(rec.source_cluster_id, []).append(rec.episode_id)

    shared = {cid: eps for cid, eps in cluster_to_eps.items() if len(eps) > 1}
    if shared:
        raise ContractViolationError(
            f"Multiple episodes share source_cluster_id (cluster independence violated): {shared}"
        )
    return {
        "independence_metadata_verified": True,
        "n_unique_source_clusters": len(cluster_to_eps),
    }


def validate_strata(records: Sequence[EpisodeClassificationRecord]) -> Dict[str, List[int]]:
    """Validates predeclared strata and returns mapping stratum -> episode indices."""
    validated = validate_episode_records(records)
    strata_map: Dict[str, List[int]] = {}
    for idx, rec in enumerate(validated):
        if not isinstance(rec.stratum, str) or not rec.stratum.strip():
            raise ContractViolationError(f"Invalid stratum for episode '{rec.episode_id}'")
        strata_map.setdefault(rec.stratum, []).append(idx)
    if not strata_map:
        raise ContractViolationError("No valid strata found")
    return {k: strata_map[k] for k in sorted(strata_map.keys())}


def aggregate_confusion_matrices(
    records: Sequence[EpisodeClassificationRecord],
    indices: Optional[Iterable[int]] = None,
) -> np.ndarray:
    """Sums episode confusion matrices for the given episode indices (with multiplicity)."""
    k = len(OPERATIONAL_MODE_CLASS_IDS)
    if indices is None:
        agg = np.zeros((k, k), dtype=np.int64)
        for rec in records:
            agg += rec.confusion_matrix
        return agg

    cm_stack = np.stack([rec.confusion_matrix for rec in records], axis=0)
    idx_arr = np.asarray(list(indices), dtype=np.int64)
    if len(idx_arr) == 0:
        raise ContractViolationError("Resampled episode index list cannot be empty")
    return cm_stack[idx_arr].sum(axis=0).astype(np.int64)


def compute_per_class_f1_from_confusion_matrix(
    cm: np.ndarray,
    class_ids: Sequence[int] = OPERATIONAL_MODE_CLASS_IDS,
    episodes_with_class: Optional[Dict[int, int]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Computes per-class support, precision, recall, and F1 from an aggregate confusion matrix."""
    k = len(class_ids)
    if cm.shape != (k, k):
        raise ContractViolationError(f"Expected confusion matrix shape ({k}, {k}), got {cm.shape}")

    per_class: Dict[str, Dict[str, Any]] = {}
    total_per_row = cm.sum(axis=1)
    total_per_col = cm.sum(axis=0)

    for idx, m in enumerate(class_ids):
        tp = int(cm[idx, idx])
        fp = int(total_per_col[idx] - tp)
        fn = int(total_per_row[idx] - tp)
        support = int(total_per_row[idx])

        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0

        entry: Dict[str, Any] = {
            "mode_id": int(m),
            "support": support,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
        }
        if episodes_with_class is not None:
            entry["episodes_with_class"] = int(episodes_with_class.get(int(m), 0))
        per_class[OPERATIONAL_MODE_NAMES[m]] = entry
    return per_class


def compute_macro_f1_from_confusion_matrix(
    cm: np.ndarray,
    class_ids: Sequence[int] = OPERATIONAL_MODE_CLASS_IDS,
) -> float:
    """Computes unweighted macro-F1 across all fixed classes [0, 1, 2, 3, 4] from aggregate CM."""
    k = len(class_ids)
    if cm.shape != (k, k):
        raise ContractViolationError(f"Expected confusion matrix shape ({k}, {k}), got {cm.shape}")

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0.0, (2.0 * tp) / np.where(denom > 0.0, denom, 1.0), 0.0)
    return float(np.mean(f1s))


def resample_stratified_episode_indices(
    strata_map: Dict[str, List[int]],
    rng: np.random.Generator,
) -> np.ndarray:
    """Draws one stratified cluster bootstrap sample of episode indices (with replacement)."""
    if not strata_map:
        raise ContractViolationError("strata_map cannot be empty")
    sampled_parts: List[np.ndarray] = []
    for stratum_key in sorted(strata_map.keys()):
        ep_indices = strata_map[stratum_key]
        if not ep_indices:
            raise ContractViolationError(f"Stratum '{stratum_key}' has no episodes")
        ep_arr = np.asarray(ep_indices, dtype=np.int64)
        drawn = rng.choice(ep_arr, size=len(ep_arr), replace=True)
        sampled_parts.append(drawn)
    return np.concatenate(sampled_parts)


def generate_bootstrap_macro_f1_distribution(
    records: Sequence[EpisodeClassificationRecord],
    strata_map: Dict[str, List[int]],
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> np.ndarray:
    """Generates bootstrap macro_f1_all_5 replicates via episode-level stratified resampling."""
    b_count = _validate_int_scalar(n_bootstrap, "n_bootstrap", minimum=1)
    seed_val = _validate_int_scalar(seed, "seed", minimum=0)
    rng = np.random.default_rng(seed_val)

    cm_stack = np.stack([rec.confusion_matrix for rec in records], axis=0)
    replicates = np.empty(b_count, dtype=np.float64)

    for b in range(b_count):
        sampled_idx = resample_stratified_episode_indices(strata_map, rng)
        cm_rep = cm_stack[sampled_idx].sum(axis=0)
        replicates[b] = compute_macro_f1_from_confusion_matrix(cm_rep)
    return replicates


def compute_percentile_confidence_bounds(
    replicates: np.ndarray,
    method: str = PERCENTILE_METHOD,
) -> Dict[str, float]:
    """Computes one-sided LCB95 (5th percentile) and two-sided 95% percentile CI."""
    if replicates.ndim != 1 or len(replicates) == 0:
        raise ContractViolationError("Bootstrap replicates must be a non-empty 1D array")
    lcb95 = float(np.percentile(replicates, 5.0, method=method))
    ci95_lower = float(np.percentile(replicates, 2.5, method=method))
    ci95_upper = float(np.percentile(replicates, 97.5, method=method))
    return {
        "lcb95": round(lcb95, 6),
        "ci95_lower": round(ci95_lower, 6),
        "ci95_upper": round(ci95_upper, 6),
        "bootstrap_mean": round(float(np.mean(replicates)), 6),
        "bootstrap_median": round(float(np.median(replicates)), 6),
        "bootstrap_std": round(float(np.std(replicates, ddof=1)) if len(replicates) > 1 else 0.0, 6),
    }


def evaluate_episode_stratified_bootstrap(
    records: Sequence[EpisodeClassificationRecord],
    n_bootstrap: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    return_replicates: bool = False,
    require_source_cluster_id: bool = False,
) -> Dict[str, Any]:
    """Runs complete episode-level stratified cluster bootstrap evaluation for macro_f1_all_5."""
    validated = validate_episode_records(records)
    independence_info = validate_cluster_independence(
        validated, require_source_cluster_id=require_source_cluster_id
    )
    strata_map = validate_strata(validated)

    agg_cm = aggregate_confusion_matrices(validated)
    point_estimate = compute_macro_f1_from_confusion_matrix(agg_cm)

    episodes_with_class: Dict[int, int] = {int(m): 0 for m in OPERATIONAL_MODE_CLASS_IDS}
    total_timesteps = 0
    for rec in validated:
        total_timesteps += len(rec.y_true)
        present = set(int(v) for v in np.unique(rec.y_true))
        for m in present:
            episodes_with_class[m] += 1

    per_class = compute_per_class_f1_from_confusion_matrix(
        agg_cm, episodes_with_class=episodes_with_class
    )
    zero_support_classes = [
        int(m)
        for m in OPERATIONAL_MODE_CLASS_IDS
        if per_class[OPERATIONAL_MODE_NAMES[m]]["support"] == 0
    ]

    replicates = generate_bootstrap_macro_f1_distribution(
        validated, strata_map, n_bootstrap=n_bootstrap, seed=seed
    )
    bounds = compute_percentile_confidence_bounds(replicates, method=PERCENTILE_METHOD)

    absent_disclosure = (
        f"Zero-support operational modes in original sample (scored 0.0, not omitted): {zero_support_classes}"
        if zero_support_classes
        else "all_5_operational_modes_present"
    )

    result: Dict[str, Any] = {
        "metric_name": "macro_f1_all_5",
        "class_ids": list(OPERATIONAL_MODE_CLASS_IDS),
        "resampling_unit": "episode",
        "independence_metadata_verified": independence_info["independence_metadata_verified"],
        "n_unique_source_clusters": independence_info["n_unique_source_clusters"],
        "n_episodes": len(validated),
        "n_timesteps": int(total_timesteps),
        "n_strata": len(strata_map),
        "strata_episode_counts": {k: len(v) for k, v in strata_map.items()},
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "quantile_method": PERCENTILE_METHOD,
        "point_estimate": round(point_estimate, 6),
        **bounds,
        "episodes_with_class": episodes_with_class,
        "zero_support_classes_in_sample": zero_support_classes,
        "absent_class_disclosure": absent_disclosure,
        "per_class": {
            name: {
                **vals,
                "precision": round(vals["precision"], 6),
                "recall": round(vals["recall"], 6),
                "f1": round(vals["f1"], 6),
            }
            for name, vals in per_class.items()
        },
        "confusion_matrix": agg_cm.tolist(),
    }
    if return_replicates:
        result["replicates"] = replicates
    return result
