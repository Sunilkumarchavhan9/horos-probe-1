"""Read-only native evaluation engine for HCTTNWorldModel (HCTT-N, P63.1).

Evaluates all 12 physical prediction heads of HCTTNWorldModel across variable
contact topologies (N in {3, 4, 5}), mixed-contact batches, dynamic contact
making/breaking, and padded future horizons H in {1, 3, 5, 10, 20} at 100 Hz.

Enforces strict scientific and security integrity:
- Separates targets from model inputs and rejects privileged fields in inputs
- Runs under model.eval() + torch.inference_mode()
- Verifies zero parameter mutation across evaluation
- Rejects non-finite model predictions
- Reports missing or unidentifiable targets honestly (NOT_AVAILABLE / UNIDENTIFIABLE)
- Explicitly reports inertia evaluation as UNSUPPORTED (no HCTT-N inertia head)
- Emits redacted aggregate reports passing verify_redacted_benchmark_output()
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .contact_tokens import assert_no_privileged_contact_data
from .contracts import (
    BENCHMARK_ACCEPTANCE_TARGETS,
    ContractViolationError,
    assert_no_privileged_keys_in_inputs,
    verify_redacted_benchmark_output,
)
from .evaluator import (
    _compute_auroc,
    _compute_calibration_metrics,
    _compute_multiclass_f1,
    _compute_r2,
    _safe_corr,
)
from .hctt_n import HCTTNWorldModel
from .runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED

HCTTN_EVAL_HORIZONS: Tuple[int, ...] = (1, 3, 5, 10, 20)
HCTTN_HEAD_NAMES: Tuple[str, ...] = (
    "delta_state",
    "net_wrench",
    "contact_forces",
    "contact_mode_probs",
    "time_to_slip",
    "contact_loss_prob",
    "dynamic_mass",
    "friction_estimates",
    "compliance_estimates",
    "stability_margin",
    "recovery_feasibility",
    "trust_score",
)


def _to_numpy(val: Any) -> np.ndarray:
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def _snapshot_model_params(model: torch.nn.Module) -> List[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def _assert_params_unchanged(model: torch.nn.Module, before: Sequence[torch.Tensor]) -> None:
    after = list(model.parameters())
    if len(after) != len(before):
        raise ContractViolationError("Model parameter count changed during read-only evaluation.")
    for p_before, p_after in zip(before, after):
        if not torch.equal(p_before, p_after.detach()):
            raise ContractViolationError("Model parameters mutated during read-only evaluation.")


def _validate_predictions_dict(preds: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    missing = [h for h in HCTTN_HEAD_NAMES if h not in preds]
    if missing:
        raise ContractViolationError(f"Missing HCTT-N prediction heads: {missing}")

    arrays: Dict[str, np.ndarray] = {}
    for name in HCTTN_HEAD_NAMES:
        arr = _to_numpy(preds[name]).astype(np.float64, copy=False)
        if not np.all(np.isfinite(arr)):
            raise ContractViolationError(f"Non-finite values detected in HCTT-N prediction head '{name}'.")
        arrays[name] = arr

    if arrays["delta_state"].ndim != 3:
        raise ContractViolationError(
            f"Head 'delta_state' must have rank 3 (B, H_fut, state_dim), got shape {arrays['delta_state'].shape}."
        )
    if arrays["contact_forces"].ndim != 4:
        raise ContractViolationError(
            f"Head 'contact_forces' must have rank 4 (B, H_fut, N_max, 3), got shape {arrays['contact_forces'].shape}."
        )

    B = arrays["delta_state"].shape[0]
    H_fut = arrays["delta_state"].shape[1]
    N_max = arrays["contact_forces"].shape[2]

    expected_shapes: Dict[str, Tuple[int, ...]] = {
        "delta_state": (B, H_fut, arrays["delta_state"].shape[2]),
        "net_wrench": (B, H_fut, 6),
        "contact_forces": (B, H_fut, N_max, 3),
        "contact_mode_probs": (B, H_fut, N_max, 5),
        "time_to_slip": (B, N_max),
        "contact_loss_prob": (B, N_max),
        "dynamic_mass": (B, 2),
        "friction_estimates": (B, N_max, 2),
        "compliance_estimates": (B, N_max),
        "stability_margin": (B, 1),
        "recovery_feasibility": (B, 4),
        "trust_score": (B, 1),
    }
    for name, exp_shape in expected_shapes.items():
        if arrays[name].ndim != len(exp_shape) or arrays[name].shape != exp_shape:
            raise ContractViolationError(
                f"Head '{name}' shape mismatch: expected {exp_shape}, got {arrays[name].shape}."
            )
    return arrays


def _resolve_reference_and_future_contact_masks(
    contact_mask: Any,
    future_contact_mask: Optional[Any],
    B: int,
    H_fut: int,
    N_max: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resolves strictly separated 2D reference-time and 3D future-step contact masks."""
    ref_arr = _to_numpy(contact_mask).astype(bool, copy=False)
    if ref_arr.ndim != 2 or ref_arr.shape != (B, N_max):
        raise ContractViolationError(
            f"contact_mask must be a 2D reference-time mask of shape ({B}, {N_max}), got {ref_arr.shape}; "
            "pass per-step future activity separately via future_contact_mask."
        )

    if future_contact_mask is None:
        fut_3d = np.broadcast_to(ref_arr[:, None, :], (B, H_fut, N_max))
    else:
        fut_arr = _to_numpy(future_contact_mask).astype(bool, copy=False)
        if fut_arr.ndim != 3 or fut_arr.shape != (B, H_fut, N_max):
            raise ContractViolationError(
                f"future_contact_mask must have shape ({B}, {H_fut}, {N_max}), got {fut_arr.shape}."
            )
        fut_3d = fut_arr
    return ref_arr, fut_3d


def _resolve_future_valid_mask(
    future_valid_mask: Optional[Any],
    B: int,
    H_fut: int,
) -> np.ndarray:
    if future_valid_mask is None:
        return np.ones((B, H_fut), dtype=bool)
    arr = _to_numpy(future_valid_mask).astype(bool, copy=False)
    if arr.shape != (B, H_fut):
        raise ContractViolationError(
            f"future_valid_mask must have shape ({B}, {H_fut}), got {arr.shape}."
        )
    return arr


def _eval_multihorizon_regression(
    pred: np.ndarray,
    target: Optional[np.ndarray],
    future_valid_mask: np.ndarray,
    horizons: Sequence[int],
) -> Dict[str, Any]:
    if target is None:
        return {"status": "NOT_AVAILABLE", "sample_count": 0, "horizons": {}, "note": "Target not provided."}
    tgt = _to_numpy(target).astype(np.float64, copy=False)
    if tgt.shape != pred.shape:
        raise ContractViolationError(f"Target shape {tgt.shape} does not match prediction shape {pred.shape}.")

    H_fut = pred.shape[1]
    finite_tgt = np.all(np.isfinite(tgt), axis=-1)
    valid_steps = future_valid_mask & finite_tgt

    horizon_metrics: Dict[str, Any] = {}
    total_valid = int(np.sum(valid_steps))
    for h in horizons:
        h_key = f"H={h}"
        if h > H_fut:
            horizon_metrics[h_key] = {"status": "NOT_AVAILABLE", "sample_count": 0, "mse": None, "rmse": None}
            continue
        sub_mask = valid_steps[:, :h]
        count = int(np.sum(sub_mask))
        if count == 0:
            horizon_metrics[h_key] = {"status": "NOT_AVAILABLE", "sample_count": 0, "mse": None, "rmse": None}
            continue
        sq_err = np.mean((pred[:, :h, :] - tgt[:, :h, :]) ** 2, axis=-1)
        mse = float(np.mean(sq_err[sub_mask]))
        horizon_metrics[h_key] = {
            "status": "EVALUATED",
            "sample_count": count,
            "mse": round(mse, 6),
            "rmse": round(float(np.sqrt(mse)), 6),
        }

    return {
        "status": "EVALUATED" if total_valid > 0 else "NOT_AVAILABLE",
        "sample_count": total_valid,
        "horizons": horizon_metrics,
    }


def _eval_contact_forces(
    pred: np.ndarray,
    target: Optional[np.ndarray],
    mask_3d: np.ndarray,
    future_valid_mask: np.ndarray,
) -> Dict[str, Any]:
    if target is None:
        return {"status": "NOT_AVAILABLE", "sample_count": 0, "mse": None, "rmse": None}
    tgt = _to_numpy(target).astype(np.float64, copy=False)
    if tgt.shape != pred.shape:
        raise ContractViolationError(f"contact_forces target shape {tgt.shape} != {pred.shape}.")
    valid = mask_3d & future_valid_mask[:, :, None] & np.all(np.isfinite(tgt), axis=-1)
    count = int(np.sum(valid))
    if count == 0:
        return {"status": "NOT_AVAILABLE", "sample_count": 0, "mse": None, "rmse": None}
    sq_err = np.mean((pred - tgt) ** 2, axis=-1)
    mse = float(np.mean(sq_err[valid]))
    return {
        "status": "EVALUATED",
        "sample_count": count,
        "mse": round(mse, 6),
        "rmse": round(float(np.sqrt(mse)), 6),
    }


def _eval_contact_mode_probs(
    pred_probs: np.ndarray,
    target_modes: Optional[np.ndarray],
    mask_3d: np.ndarray,
    future_valid_mask: np.ndarray,
) -> Dict[str, Any]:
    if target_modes is None:
        return {
            "status": "NOT_AVAILABLE",
            "sample_count": 0,
            "macro_f1_all_5": None,
            "macro_f1_present_modes": None,
            "ece": None,
            "brier_score": None,
        }
    tgt = _to_numpy(target_modes)
    expected_shape = pred_probs.shape[:-1]
    if tgt.shape != expected_shape:
        raise ContractViolationError(f"contact_mode_probs target shape {tgt.shape} != {expected_shape}.")

    valid = mask_3d & future_valid_mask[:, :, None] & np.isfinite(tgt) & (tgt >= 0) & (tgt < 5)
    count = int(np.sum(valid))
    if count == 0:
        return {
            "status": "NOT_AVAILABLE",
            "sample_count": 0,
            "macro_f1_all_5": None,
            "macro_f1_present_modes": None,
            "ece": None,
            "brier_score": None,
        }

    probs_flat = pred_probs[valid]
    row_sums = np.sum(probs_flat, axis=-1, keepdims=True)
    probs_flat = np.where(row_sums > 0.0, probs_flat / np.maximum(row_sums, 1e-12), 0.2)
    y_true = tgt[valid].astype(np.int64)
    y_pred = np.argmax(probs_flat, axis=-1)

    f1_res = _compute_multiclass_f1(y_true, y_pred)
    cal_res = _compute_calibration_metrics(probs_flat, y_true)
    return {
        "status": "EVALUATED",
        "sample_count": count,
        "macro_f1_all_5": f1_res["macro_f1_all_5"],
        "macro_f1_present_modes": f1_res["macro_f1_present_modes"],
        "per_class": f1_res["per_class"],
        "ece": cal_res["ece"],
        "brier_score": cal_res["brier_score"],
    }


def _eval_masked_scalar_mae(
    pred: np.ndarray,
    target: Optional[np.ndarray],
    active_mask: np.ndarray,
    identifiable_mask: Optional[np.ndarray] = None,
    compute_r2: bool = False,
) -> Dict[str, Any]:
    if target is None:
        out: Dict[str, Any] = {"status": "NOT_AVAILABLE", "sample_count": 0, "mae": None}
        if compute_r2:
            out["r2"] = None
        return out
    tgt = _to_numpy(target).astype(np.float64, copy=False)
    if tgt.shape != pred.shape:
        raise ContractViolationError(f"Target shape {tgt.shape} != {pred.shape}.")
    valid = active_mask & np.isfinite(tgt)
    if identifiable_mask is not None:
        id_mask = _to_numpy(identifiable_mask).astype(bool, copy=False)
        if id_mask.shape != pred.shape:
            raise ContractViolationError(f"Identifiable mask shape {id_mask.shape} != {pred.shape}.")
        valid = valid & id_mask
    count = int(np.sum(valid))
    if count == 0:
        out = {"status": "UNIDENTIFIABLE", "sample_count": 0, "mae": None}
        if compute_r2:
            out["r2"] = None
        return out
    mae = float(np.mean(np.abs(pred[valid] - tgt[valid])))
    out = {"status": "EVALUATED", "sample_count": count, "mae": round(mae, 6)}
    if compute_r2:
        out["r2"] = _compute_r2(tgt[valid], pred[valid])
    return out


def _eval_contact_loss_prob(
    pred: np.ndarray,
    target: Optional[np.ndarray],
    mask_2d: np.ndarray,
) -> Dict[str, Any]:
    if target is None:
        return {"status": "NOT_AVAILABLE", "sample_count": 0, "auroc": None, "brier_score": None}
    tgt = _to_numpy(target).astype(np.float64, copy=False)
    if tgt.shape != pred.shape:
        raise ContractViolationError(f"contact_loss_prob target shape {tgt.shape} != {pred.shape}.")
    valid = mask_2d & np.isfinite(tgt)
    count = int(np.sum(valid))
    if count == 0:
        return {"status": "NOT_AVAILABLE", "sample_count": 0, "auroc": None, "brier_score": None}
    p = np.clip(pred[valid], 0.0, 1.0)
    y = tgt[valid].astype(np.int64)
    brier = float(np.mean((p - y) ** 2))
    return {
        "status": "EVALUATED",
        "sample_count": count,
        "auroc": _compute_auroc(p, y),
        "brier_score": round(brier, 6),
    }


def _eval_dynamic_mass(
    pred_mass: np.ndarray,
    target_mass: Optional[np.ndarray],
    qualified_mask: Optional[np.ndarray],
) -> Dict[str, Any]:
    if target_mass is None:
        return {"status": "NOT_AVAILABLE", "sample_count": 0, "r2": None, "mae": None}
    if qualified_mask is None:
        return {
            "status": "UNIDENTIFIABLE",
            "sample_count": 0,
            "r2": None,
            "mae": None,
            "note": "Explicitly qualified dynamic acceleration mask required for mass evaluation.",
        }
    tgt = _to_numpy(target_mass).astype(np.float64, copy=False).reshape(-1)
    q_mask = _to_numpy(qualified_mask).astype(bool, copy=False).reshape(-1)
    B = pred_mass.shape[0]
    if tgt.shape != (B,) or q_mask.shape != (B,):
        raise ContractViolationError(f"dynamic_mass target/mask must have length {B}.")
    valid = q_mask & np.isfinite(tgt)
    count = int(np.sum(valid))
    if count == 0:
        return {
            "status": "UNIDENTIFIABLE",
            "sample_count": 0,
            "r2": None,
            "mae": None,
            "note": "Zero explicitly qualified dynamic segments.",
        }
    p_val = pred_mass[valid, 0]
    t_val = tgt[valid]
    mae = float(np.mean(np.abs(p_val - t_val)))
    corr = _safe_corr(t_val, p_val)
    return {
        "status": "EVALUATED",
        "sample_count": count,
        "r2": _compute_r2(t_val, p_val),
        "mae": round(mae, 6),
        "pearson_r": corr["pearson_r"],
        "spearman_rho": corr["spearman_rho"],
    }


def _eval_friction_estimates(
    pred_friction: np.ndarray,
    target_mu: Optional[np.ndarray],
    mask_2d: np.ndarray,
    identifiable_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    if target_mu is None:
        return {
            "status": "NOT_AVAILABLE",
            "sample_count": 0,
            "r2": None,
            "mae": None,
            "pearson_r": None,
            "spearman_rho": None,
        }
    tgt = _to_numpy(target_mu).astype(np.float64, copy=False)
    if tgt.shape != mask_2d.shape:
        raise ContractViolationError(f"friction target shape {tgt.shape} != {mask_2d.shape}.")
    valid = mask_2d & np.isfinite(tgt)
    if identifiable_mask is not None:
        id_mask = _to_numpy(identifiable_mask).astype(bool, copy=False)
        if id_mask.shape != mask_2d.shape:
            raise ContractViolationError(f"friction identifiable mask shape {id_mask.shape} != {mask_2d.shape}.")
        valid = valid & id_mask
    count = int(np.sum(valid))
    if count == 0:
        return {
            "status": "UNIDENTIFIABLE",
            "sample_count": 0,
            "r2": None,
            "mae": None,
            "pearson_r": None,
            "spearman_rho": None,
        }
    p_val = pred_friction[valid, 0]
    t_val = tgt[valid]
    mae = float(np.mean(np.abs(p_val - t_val)))
    corr = _safe_corr(t_val, p_val)
    return {
        "status": "EVALUATED",
        "sample_count": count,
        "r2": _compute_r2(t_val, p_val),
        "mae": round(mae, 6),
        "pearson_r": corr["pearson_r"],
        "spearman_rho": corr["spearman_rho"],
    }


def _eval_recovery_feasibility(
    pred_logits_or_probs: np.ndarray,
    target_cls: Optional[np.ndarray],
) -> Dict[str, Any]:
    if target_cls is None:
        return {"status": "NOT_AVAILABLE", "sample_count": 0, "accuracy": None, "macro_f1": None, "ece": None, "brier_score": None}
    B = pred_logits_or_probs.shape[0]
    tgt = _to_numpy(target_cls).reshape(-1)
    if tgt.shape != (B,):
        raise ContractViolationError(f"recovery_feasibility target must have length {B}, got {tgt.shape}.")
    valid = np.isfinite(tgt) & (tgt >= 0) & (tgt < 4)
    count = int(np.sum(valid))
    if count == 0:
        return {"status": "NOT_AVAILABLE", "sample_count": 0, "accuracy": None, "macro_f1": None, "ece": None, "brier_score": None}

    raw = pred_logits_or_probs[valid]
    # Convert logits to probabilities via numerically stable softmax if not already a valid simplex
    if np.any(raw < 0.0) or not np.allclose(np.sum(raw, axis=-1), 1.0, atol=1e-3):
        shifted = raw - np.max(raw, axis=-1, keepdims=True)
        exp_raw = np.exp(shifted)
        probs = exp_raw / np.sum(exp_raw, axis=-1, keepdims=True)
    else:
        probs = raw

    y_true = tgt[valid].astype(np.int64)
    y_pred = np.argmax(probs, axis=-1)
    acc = float(np.mean(y_pred == y_true))
    f1s: List[float] = []
    for c in range(4):
        if np.any(y_true == c):
            tp = int(np.sum((y_true == c) & (y_pred == c)))
            fp = int(np.sum((y_true != c) & (y_pred == c)))
            fn = int(np.sum((y_true == c) & (y_pred != c)))
            denom = 2 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    cal = _compute_calibration_metrics(probs, y_true)
    return {
        "status": "EVALUATED",
        "sample_count": count,
        "accuracy": round(acc, 6),
        "macro_f1": round(float(np.mean(f1s)), 6) if f1s else 0.0,
        "ece": cal["ece"],
        "brier_score": cal["brier_score"],
    }


def _eval_trust_score(
    pred_trust: np.ndarray,
    target_failure: Optional[np.ndarray],
) -> Dict[str, Any]:
    if target_failure is None:
        return {"status": "NOT_AVAILABLE", "sample_count": 0, "failure_auroc": None, "brier_score": None}
    B = pred_trust.shape[0]
    tgt = _to_numpy(target_failure).astype(np.float64, copy=False).reshape(-1)
    if tgt.shape != (B,):
        raise ContractViolationError(f"trust_score target_failure must have length {B}, got {tgt.shape}.")
    valid = np.isfinite(tgt)
    count = int(np.sum(valid))
    if count == 0:
        return {"status": "NOT_AVAILABLE", "sample_count": 0, "failure_auroc": None, "brier_score": None}

    trust = np.clip(pred_trust[valid, 0], 0.0, 1.0)
    fail_y = tgt[valid].astype(np.int64)
    failure_score = 1.0 - trust
    brier = float(np.mean((failure_score - fail_y) ** 2))
    return {
        "status": "EVALUATED",
        "sample_count": count,
        "failure_auroc": _compute_auroc(failure_score, fail_y),
        "brier_score": round(brier, 6),
    }


class HCTTNReadOnlyEvaluator:
    """Native, read-only evaluation engine for HCTTNWorldModel (12 heads, N in {3, 4, 5})."""

    def __init__(
        self,
        target_loader: Optional[Any] = None,
        horizons: Sequence[int] = HCTTN_EVAL_HORIZONS,
    ):
        self.target_loader = target_loader
        self.horizons = tuple(int(h) for h in horizons)

    def evaluate_predictions(
        self,
        predictions: Mapping[str, Any],
        targets: Optional[Mapping[str, Any]],
        contact_mask: Any,
        future_valid_mask: Optional[Any] = None,
        future_contact_mask: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Evaluates pre-computed HCTT-N 12-head predictions against separated targets.

        Args:
            contact_mask: 2D reference-time active contact mask of shape (B, N_max).
            future_valid_mask: Optional 2D future-step valid mask of shape (B, H_fut).
            future_contact_mask: Optional 3D per-future-step contact activity mask of shape (B, H_fut, N_max).
        """
        preds = _validate_predictions_dict(predictions)
        tgt_map: Mapping[str, Any] = targets or {}

        B, H_fut, _ = preds["delta_state"].shape
        N_max = preds["contact_forces"].shape[2]
        mask_2d, mask_3d = _resolve_reference_and_future_contact_masks(
            contact_mask=contact_mask,
            future_contact_mask=future_contact_mask,
            B=B,
            H_fut=H_fut,
            N_max=N_max,
        )
        fut_mask = _resolve_future_valid_mask(future_valid_mask, B, H_fut)

        per_sample_n = np.sum(mask_2d, axis=-1).astype(int)
        topology_counts: Dict[str, int] = {}
        for n_val in sorted(set(int(x) for x in per_sample_n)):
            topology_counts[f"N={n_val}"] = int(np.sum(per_sample_n == n_val))

        head_metrics = {
            "delta_state": _eval_multihorizon_regression(
                preds["delta_state"], tgt_map.get("delta_state"), fut_mask, self.horizons
            ),
            "net_wrench": _eval_multihorizon_regression(
                preds["net_wrench"], tgt_map.get("net_wrench"), fut_mask, self.horizons
            ),
            "contact_forces": _eval_contact_forces(
                preds["contact_forces"], tgt_map.get("contact_forces"), mask_3d, fut_mask
            ),
            "contact_mode_probs": _eval_contact_mode_probs(
                preds["contact_mode_probs"], tgt_map.get("contact_mode_probs"), mask_3d, fut_mask
            ),
            "time_to_slip": _eval_masked_scalar_mae(
                preds["time_to_slip"],
                tgt_map.get("time_to_slip"),
                mask_2d,
                tgt_map.get("time_to_slip_identifiable_mask"),
                compute_r2=False,
            ),
            "contact_loss_prob": _eval_contact_loss_prob(
                preds["contact_loss_prob"], tgt_map.get("contact_loss_prob"), mask_2d
            ),
            "dynamic_mass": _eval_dynamic_mass(
                preds["dynamic_mass"],
                tgt_map.get("dynamic_mass"),
                tgt_map.get("dynamic_mass_qualified_mask"),
            ),
            "friction_estimates": _eval_friction_estimates(
                preds["friction_estimates"],
                tgt_map.get("friction_estimates"),
                mask_2d,
                tgt_map.get("friction_identifiable_mask"),
            ),
            "compliance_estimates": _eval_masked_scalar_mae(
                preds["compliance_estimates"],
                tgt_map.get("compliance_estimates"),
                mask_2d,
                tgt_map.get("compliance_identifiable_mask"),
                compute_r2=True,
            ),
            "stability_margin": _eval_masked_scalar_mae(
                preds["stability_margin"],
                tgt_map.get("stability_margin"),
                np.ones((B, 1), dtype=bool),
                compute_r2=False,
            ),
            "recovery_feasibility": _eval_recovery_feasibility(
                preds["recovery_feasibility"], tgt_map.get("recovery_feasibility")
            ),
            "trust_score": _eval_trust_score(
                preds["trust_score"], tgt_map.get("trust_score_failure")
            ),
            "inertia": {
                "status": "UNSUPPORTED",
                "sample_count": 0,
                "reason": "HCTTNWorldModel has no independent inertia prediction head.",
            },
        }

        report: Dict[str, Any] = {
            "evaluator": "HCTTNReadOnlyEvaluator",
            "control_rate_hz": 100,
            "horizons": list(self.horizons),
            "batch_summary": {
                "sample_count": int(B),
                "future_horizon": int(H_fut),
                "max_contacts": int(N_max),
                "contact_topology_counts": topology_counts,
            },
            "head_metrics": head_metrics,
            "benchmark_targets": dict(BENCHMARK_ACCEPTANCE_TARGETS),
            "unresolved_decisions": {
                "contact_mode_macro_f1_gate": "FLAGGED_FOR_APPROVAL (0.85 locked vs 0.800/0.850 dual gate)",
                "mass_acceleration_conditioning": "FLAGGED_FOR_APPROVAL (|a| > 0.05 m/s^2 proposed)",
            },
            "governance": {
                "TRAINING_PERMITTED": int(TRAINING_PERMITTED),
                "EXECUTION_AUTHORIZED": int(EXECUTION_AUTHORIZED),
                "NEW_HOLDOUT_GENERATION": "NOT_AUTHORIZED",
                "FINAL_HOLDOUT_EVALUATION": "BLOCKED",
            },
        }
        verify_redacted_benchmark_output(report)
        return report

    def evaluate_model(
        self,
        model: HCTTNWorldModel,
        inputs: Mapping[str, Any],
        targets: Optional[Mapping[str, Any]] = None,
        future_valid_mask: Optional[Any] = None,
        future_contact_mask: Optional[Any] = None,
        hist_mask: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Runs read-only HCTTNWorldModel inference under eval()+inference_mode() and evaluates all 12 heads."""
        if not isinstance(model, HCTTNWorldModel):
            raise ContractViolationError("HCTTNReadOnlyEvaluator requires an HCTTNWorldModel instance.")
        if hist_mask is not None:
            hm_arr = _to_numpy(hist_mask).astype(bool, copy=False)
            if not np.all(hm_arr):
                raise ContractViolationError(
                    "Left-padded or invalid history rows (hist_mask == False) are prohibited in HCTT-N evaluation."
                )

        # Validate strictly non-privileged inference inputs
        assert_no_privileged_keys_in_inputs(inputs)
        assert_no_privileged_contact_data(inputs)
        if inputs.get("metadata") is not None:
            assert_no_privileged_keys_in_inputs(inputs["metadata"])
            assert_no_privileged_contact_data(inputs["metadata"])

        params_before = _snapshot_model_params(model)
        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                preds = model(
                    hist_states=inputs["hist_states"],
                    hist_actions=inputs["hist_actions"],
                    hist_contact_tokens=inputs["hist_contact_tokens"],
                    contact_mask=inputs["contact_mask"],
                    future_actions=inputs["future_actions"],
                    probing_path1_features=inputs.get("probing_path1_features"),
                    probing_path2_features=inputs.get("probing_path2_features"),
                    metadata=inputs.get("metadata"),
                )
        finally:
            if was_training:
                model.train()

        _assert_params_unchanged(model, params_before)
        cm_raw = inputs["contact_mask"]
        cm_np = _to_numpy(cm_raw)
        if cm_np.ndim == 3:
            # A 3D contact_mask passed to the model always represents history (B, T_hist, N_max),
            # even when T_hist == H_fut; its final history step is the reference-time mask.
            ref_contact_mask = cm_np[:, -1, :]
        else:
            ref_contact_mask = cm_raw
        return self.evaluate_predictions(
            predictions=preds,
            targets=targets,
            contact_mask=ref_contact_mask,
            future_valid_mask=future_valid_mask,
            future_contact_mask=future_contact_mask,
        )
