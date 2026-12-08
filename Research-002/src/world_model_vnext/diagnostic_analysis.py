"""Read-only scientific diagnostic & error analysis for trained HCTT-256 checkpoints.

Strictly operates on frozen checkpoints (e.g., `best.pt`) and the approved
Stage 3 validation split (`val`) ONLY. Performs zero gradient updates, zero
simulator rollouts, and zero calibration/test/holdout access.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .contracts import (
    LOCKED_HCTT_CONFIG,
    OPERATIONAL_MODE_NAMES,
    SUPPORTED_OPERATIONAL_MODE_IDS,
)
from .dataset import HCTTTemporalDataset, split_batch_inputs_and_targets
from .evaluator import (
    HCTTReadOnlyEvaluator,
    _compute_auroc,
    _compute_calibration_metrics,
    _compute_multiclass_f1,
    _compute_r2,
    _safe_corr,
)
from .hctt import HCTTWorldModel
from .losses import HCTTMultiObjectiveLoss
from .target_loader import AuditTargetLoader
from .trainer import HCTTTrainingConfig, compute_split_sha256, evaluate_b1_b4_validation


def _group_regression_stats(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0:
        return {"n": 0}
    err = yp - yt
    return {
        "n": int(yt.size),
        "true_mean": round(float(np.mean(yt)), 4),
        "true_std": round(float(np.std(yt)), 4),
        "pred_mean": round(float(np.mean(yp)), 4),
        "pred_std": round(float(np.std(yp)), 4),
        "bias": round(float(np.mean(err)), 4),
        "mae": round(float(np.mean(np.abs(err))), 4),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "r2": _compute_r2(yt, yp),
        **_safe_corr(yt, yp),
    }


def _confusion_matrix_5x5(y_true: Sequence[int] | np.ndarray, y_pred: Sequence[int] | np.ndarray) -> List[List[int]]:
    cm = np.zeros((5, 5), dtype=np.int64)
    yt = np.asarray(y_true, dtype=np.int64).tolist()
    yp = np.asarray(y_pred, dtype=np.int64).tolist()
    for t_val, p_val in zip(yt, yp):
        if 0 <= t_val < 5 and 0 <= p_val < 5:
            cm[t_val, p_val] += 1
    return cm.tolist()


def run_frozen_checkpoint_diagnostic(
    *,
    best_ckpt_path: Path | str,
    last_ckpt_path: Path | str,
    production_root: Path | str,
    split_manifest_path: Path | str,
    phase34_checkpoint_root: Path | str,
    train_config_path: Path | str,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Runs complete read-only scientific diagnostic on frozen `best.pt` using Stage 3 val split ONLY."""
    best_path = Path(best_ckpt_path)
    last_path = Path(last_ckpt_path)
    prod_root = Path(production_root)
    split_manifest = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    val_ids = list(split_manifest["splits"]["val"]["sample_ids"])
    val_sha = compute_split_sha256(val_ids)

    train_cfg = HCTTTrainingConfig.from_json(train_config_path)
    if val_sha != train_cfg.expected_val_split_sha256:
        raise ValueError(f"Validation split SHA-256 mismatch: {val_sha} != {train_cfg.expected_val_split_sha256}")

    # Load frozen checkpoints on CPU for read-only inspection
    best_sha256 = hashlib.sha256(best_path.read_bytes()).hexdigest()
    last_sha256 = hashlib.sha256(last_path.read_bytes()).hexdigest()
    best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
    last_payload = torch.load(last_path, map_location="cpu", weights_only=False)

    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    model.load_state_dict(best_payload["model_state_dict"])
    model.eval()
    loss_fn = HCTTMultiObjectiveLoss(LOCKED_HCTT_CONFIG)

    # Strictly allowlist ONLY Stage 3 val split (calib & test remain sealed!)
    val_ds_all = HCTTTemporalDataset(prod_root / "training", allowed_sample_ids=val_ids)
    val_ds_prelift = HCTTTemporalDataset(prod_root / "training", task_filter="compliant_prelift", allowed_sample_ids=val_ids)
    val_ds_pih = HCTTTemporalDataset(prod_root / "training", task_filter="peg_in_hole", allowed_sample_ids=val_ids)
    audit_loader = AuditTargetLoader(prod_root, allowed_sample_ids=val_ids)
    evaluator = HCTTReadOnlyEvaluator(audit_loader)

    # 1. Task-stratified HCTT evaluation & B1-B4 baseline comparison on identical val episodes
    task_hctt_eval = {
        "compliant_prelift": evaluator.evaluate_hctt(model, val_ds_prelift, batch_size=batch_size),
        "peg_in_hole": evaluator.evaluate_hctt(model, val_ds_pih, batch_size=batch_size),
        "aggregate": evaluator.evaluate_hctt(model, val_ds_all, batch_size=batch_size),
    }
    b1_b4_val = evaluate_b1_b4_validation(
        val_ds=val_ds_all,
        audit_loader=audit_loader,
        checkpoint_root=phase34_checkpoint_root,
        condition="M0_passive",
        batch_size=64,
    )

    # 2. Granular per-window & per-step diagnostic pass (strictly torch.no_grad())
    win_tasks: List[str] = []
    win_strata: List[str] = []
    win_regimes: List[str] = []
    win_hist_lens: List[int] = []
    win_true_mu: List[float] = []
    win_pred_mu: List[float] = []
    win_true_mass: List[float] = []
    win_pred_mass: List[float] = []
    win_unc1: List[float] = []
    win_trust: List[float] = []
    win_err1: List[float] = []
    win_anchor_fn_mean: List[float] = []
    win_anchor_obj_z: List[float] = []

    step_true_m: List[int] = []
    step_pred_m: List[int] = []
    step_tasks: List[str] = []
    step_strata: List[str] = []
    step_regimes: List[str] = []
    step_hist_lens: List[int] = []
    step_horizons: List[int] = []
    step_probs_all: List[np.ndarray] = []

    loss_accum: Dict[str, Dict[str, List[float]]] = {
        "compliant_prelift": defaultdict(list),
        "peg_in_hole": defaultdict(list),
    }

    with torch.no_grad():
        for task_name, ds in (("compliant_prelift", val_ds_prelift), ("peg_in_hole", val_ds_pih)):
            batches = ds.iter_homogeneous_batches(batch_size=batch_size, task=task_name, shuffle=False)
            for batch in batches:
                mi, st = split_batch_inputs_and_targets(batch)
                at = audit_loader.get_batch_targets(
                    batch["sample_ids"],
                    batch["anchor_steps"],
                    st["future_mask"],
                    horizon=LOCKED_HCTT_CONFIG.max_future_horizon,
                )
                out = model(**mi)
                losses = loss_fn(out, st, at)
                for lk in ("loss_total", "l_sim_dynamics", "l_state_mse", "l_wrench_mse", "l_mode_focal", "l_sys_id", "l_distill"):
                    loss_accum[task_name][lk].append(float(losses[lk].item()))

                B = len(batch["sample_ids"])
                pred_mu = out["pred_friction_mu"].numpy()
                pred_mass = out["pred_mass_kg"].numpy()
                true_mu = at["target_mu"].numpy()
                true_mass = at["target_mass"].numpy()
                unc1 = out["pred_uncertainty_total"][:, 0].numpy()
                trust = out["pred_epistemic_trust_score"].numpy()
                err1 = np.linalg.norm(
                    out["pred_next_states"][:, 0, :].numpy() - st["target_next_states"][:, 0, :].numpy(),
                    axis=-1,
                )
                anchor_states = batch["hist_states"][:, -1, :].numpy()

                for i in range(B):
                    win_tasks.append(task_name)
                    win_strata.append(str(at["strata"][i]))
                    win_regimes.append(str(at["regimes"][i]))
                    win_hist_lens.append(int(batch["valid_hist_lens"][i]))
                    win_true_mu.append(float(true_mu[i]))
                    win_pred_mu.append(float(pred_mu[i]))
                    win_true_mass.append(float(true_mass[i]))
                    win_pred_mass.append(float(pred_mass[i]))
                    win_unc1.append(float(unc1[i]))
                    win_trust.append(float(trust[i]))
                    win_err1.append(float(err1[i]))
                    if task_name == "compliant_prelift":
                        win_anchor_fn_mean.append(float(np.mean(anchor_states[i, 12:16])))
                        win_anchor_obj_z.append(float(anchor_states[i, 22]))
                    else:
                        win_anchor_fn_mean.append(float("nan"))
                        win_anchor_obj_z.append(float(anchor_states[i, 2]))

                f_mask = st["future_mask"].numpy().astype(bool)
                t_modes = at["target_modes"].numpy()
                p_probs = out["pred_mode_probs"].numpy()
                p_modes = np.argmax(p_probs, axis=-1)

                for i in range(B):
                    for h_idx in range(f_mask.shape[1]):
                        if f_mask[i, h_idx] and t_modes[i, h_idx] >= 0:
                            step_true_m.append(int(t_modes[i, h_idx]))
                            step_pred_m.append(int(p_modes[i, h_idx]))
                            step_tasks.append(task_name)
                            step_strata.append(str(at["strata"][i]))
                            step_regimes.append(str(at["regimes"][i]))
                            step_hist_lens.append(int(batch["valid_hist_lens"][i]))
                            step_horizons.append(h_idx + 1)
                            step_probs_all.append(p_probs[i, h_idx])

    # 3. Friction & mass diagnostics
    w_task = np.array(win_tasks)
    w_stratum = np.array(win_strata)
    w_regime = np.array(win_regimes)
    w_tmu = np.array(win_true_mu)
    w_pmu = np.array(win_pred_mu)
    w_tmass = np.array(win_true_mass)
    w_pmass = np.array(win_pred_mass)
    w_unc1 = np.array(win_unc1)
    w_trust = np.array(win_trust)
    w_err1 = np.array(win_err1)

    sys_id_diag: Dict[str, Any] = {
        "overall": {
            "friction": _group_regression_stats(w_tmu, w_pmu),
            "mass": _group_regression_stats(w_tmass, w_pmass),
        },
        "by_task": {},
        "by_task_and_stratum": {},
        "by_task_and_regime": {},
        "by_friction_value": {},
        "by_mass_value": {},
        "shortcut_correlations": {
            "task_is_pih_vs_pred_mu": _safe_corr((w_task == "peg_in_hole").astype(float), w_pmu),
            "task_is_pih_vs_true_mu": _safe_corr((w_task == "peg_in_hole").astype(float), w_tmu),
            "task_is_pih_vs_pred_mass": _safe_corr((w_task == "peg_in_hole").astype(float), w_pmass),
            "task_is_pih_vs_true_mass": _safe_corr((w_task == "peg_in_hole").astype(float), w_tmass),
        },
    }
    for t_name in ("compliant_prelift", "peg_in_hole"):
        m_t = w_task == t_name
        sys_id_diag["by_task"][t_name] = {
            "friction": _group_regression_stats(w_tmu[m_t], w_pmu[m_t]),
            "mass": _group_regression_stats(w_tmass[m_t], w_pmass[m_t]),
        }
        for st_val in sorted(set(w_stratum[m_t].tolist())):
            m_ts = m_t & (w_stratum == st_val)
            sys_id_diag["by_task_and_stratum"][f"{t_name}__{st_val}"] = {
                "friction": _group_regression_stats(w_tmu[m_ts], w_pmu[m_ts]),
                "mass": _group_regression_stats(w_tmass[m_ts], w_pmass[m_ts]),
            }
        for rg_val in sorted(set(w_regime[m_t].tolist())):
            m_tr = m_t & (w_regime == rg_val)
            sys_id_diag["by_task_and_regime"][f"{t_name}__{rg_val}"] = {
                "friction": _group_regression_stats(w_tmu[m_tr], w_pmu[m_tr]),
                "mass": _group_regression_stats(w_tmass[m_tr], w_pmass[m_tr]),
            }

    for mu_val in sorted(set(round(float(x), 3) for x in w_tmu)):
        m_v = np.isclose(w_tmu, mu_val, atol=1e-3)
        sys_id_diag["by_friction_value"][str(mu_val)] = _group_regression_stats(w_tmu[m_v], w_pmu[m_v])
    for mass_val in sorted(set(round(float(x), 3) for x in w_tmass)):
        m_v = np.isclose(w_tmass, mass_val, atol=1e-3)
        sys_id_diag["by_mass_value"][str(mass_val)] = _group_regression_stats(w_tmass[m_v], w_pmass[m_v])

    # 4. Contact-mode confusion & timing diagnostics
    s_true = np.array(step_true_m, dtype=np.int64)
    s_pred = np.array(step_pred_m, dtype=np.int64)
    s_task = np.array(step_tasks)
    s_stratum = np.array(step_strata)
    s_hlen = np.array(step_hist_lens)
    s_hor = np.array(step_horizons)
    s_probs = np.stack(step_probs_all, axis=0)

    contact_diag: Dict[str, Any] = {
        "overall": {
            "confusion_matrix_5x5": _confusion_matrix_5x5(s_true, s_pred),
            "metrics": _compute_multiclass_f1(s_true, s_pred),
            "calibration": _compute_calibration_metrics(s_probs, s_true),
        },
        "by_task": {},
        "by_task_and_stratum": {},
        "by_valid_hist_len": {},
        "by_horizon_bucket": {},
    }
    for t_name in ("compliant_prelift", "peg_in_hole"):
        m_t = s_task == t_name
        contact_diag["by_task"][t_name] = {
            "confusion_matrix_5x5": _confusion_matrix_5x5(s_true[m_t], s_pred[m_t]),
            "metrics": _compute_multiclass_f1(s_true[m_t], s_pred[m_t]),
        }
        for st_val in sorted(set(s_stratum[m_t].tolist())):
            m_ts = m_t & (s_stratum == st_val)
            contact_diag["by_task_and_stratum"][f"{t_name}__{st_val}"] = {
                "confusion_matrix_5x5": _confusion_matrix_5x5(s_true[m_ts], s_pred[m_ts]),
                "metrics": _compute_multiclass_f1(s_true[m_ts], s_pred[m_ts]),
            }

    for h_len in (1, 2, 5, 10):
        m_h = s_hlen == h_len if h_len < 10 else s_hlen >= 10
        if np.any(m_h):
            contact_diag["by_valid_hist_len"][str(h_len)] = _compute_multiclass_f1(s_true[m_h], s_pred[m_h])

    for label, lo, hi in (("H_1", 1, 1), ("H_2_5", 2, 5), ("H_6_10", 6, 10), ("H_11_20", 11, 20)):
        m_hb = (s_hor >= lo) & (s_hor <= hi)
        if np.any(m_hb):
            contact_diag["by_horizon_bucket"][label] = _compute_multiclass_f1(s_true[m_hb], s_pred[m_hb])

    # 5. Uncertainty & OOD audit (validation only; conformal calibration remains uncalibrated)
    ood_labels = (w_stratum != "nominal").astype(np.int64)
    ood_diag: Dict[str, Any] = {
        "conformal_status": {
            "trust_calibrated": bool(model.trust_calibrated.item()),
            "conformal_coverage": "UNCALIBRATED_PRETRAINING",
            "requires_authorized_calib_split": True,
        },
        "overall": {
            "n_windows": int(len(w_unc1)),
            "n_nominal": int(np.sum(ood_labels == 0)),
            "n_non_nominal": int(np.sum(ood_labels == 1)),
            "ood_auroc_uncertainty": _compute_auroc(w_unc1, ood_labels),
            "ood_auroc_1_minus_trust": _compute_auroc(1.0 - w_trust, ood_labels),
            "uncertainty_error_corr": _safe_corr(w_unc1, w_err1),
        },
        "by_task": {},
    }
    for t_name in ("compliant_prelift", "peg_in_hole"):
        m_t = w_task == t_name
        ood_diag["by_task"][t_name] = {
            "n_windows": int(np.sum(m_t)),
            "n_nominal": int(np.sum(ood_labels[m_t] == 0)),
            "n_non_nominal": int(np.sum(ood_labels[m_t] == 1)),
            "ood_auroc_uncertainty": _compute_auroc(w_unc1[m_t], ood_labels[m_t]),
            "ood_auroc_1_minus_trust": _compute_auroc(1.0 - w_trust[m_t], ood_labels[m_t]),
            "uncertainty_error_corr": _safe_corr(w_unc1[m_t], w_err1[m_t]),
        }

    # 6. Objective & optimizer-state utilization audit (from saved best.pt, no training)
    objective_audit: Dict[str, Any] = {"by_task": {}, "weights": {
        "sim_dynamics": LOCKED_HCTT_CONFIG.weight_sim_dynamics,
        "mode_focal": LOCKED_HCTT_CONFIG.weight_mode_focal,
        "sys_id": LOCKED_HCTT_CONFIG.weight_sys_id,
        "distill": LOCKED_HCTT_CONFIG.weight_distill,
    }}
    for t_name in ("compliant_prelift", "peg_in_hole"):
        raw = {k: round(float(np.mean(v)), 6) for k, v in loss_accum[t_name].items()}
        w_sim = LOCKED_HCTT_CONFIG.weight_sim_dynamics * raw["l_sim_dynamics"]
        w_mode = LOCKED_HCTT_CONFIG.weight_mode_focal * raw["l_mode_focal"]
        w_sys = LOCKED_HCTT_CONFIG.weight_sys_id * raw["l_sys_id"]
        w_dist = LOCKED_HCTT_CONFIG.weight_distill * raw["l_distill"]
        denom = max(1e-12, w_sim + w_mode + w_sys + w_dist)
        objective_audit["by_task"][t_name] = {
            "raw_means": raw,
            "weighted_contributions": {
                "sim_dynamics": round(w_sim, 6),
                "mode_focal": round(w_mode, 6),
                "sys_id": round(w_sys, 6),
                "distill": round(w_dist, 6),
            },
            "share_pct": {
                "sim_dynamics": round(100.0 * w_sim / denom, 2),
                "mode_focal": round(100.0 * w_mode / denom, 2),
                "sys_id": round(100.0 * w_sys / denom, 2),
                "distill": round(100.0 * w_dist / denom, 2),
            },
        }

    # Optimizer exp_avg_sq utilization per top-level module from saved best.pt
    opt_state = best_payload.get("optimizer_state_dict", {}).get("state", {})
    param_to_module: Dict[int, str] = {}
    idx = 0
    for name, _ in model.named_parameters():
        mod = name.split(".")[0]
        param_to_module[idx] = mod
        idx += 1
    mod_v_norms: Dict[str, List[float]] = defaultdict(list)
    for p_idx, st_dict in opt_state.items():
        if isinstance(p_idx, int) and "exp_avg_sq" in st_dict and p_idx in param_to_module:
            mod_v_norms[param_to_module[p_idx]].append(float(st_dict["exp_avg_sq"].float().mean().item()))
    module_opt_activity = {
        m: round(float(np.mean(vals)), 8) for m, vals in sorted(mod_v_norms.items()) if vals
    }

    # 7. Checkpoint & artifact integrity manifest
    artifact_manifest = {
        "experiment_id": best_payload["train_config"]["experiment_id"],
        "config_sha256": best_payload["config_sha256"],
        "fingerprints": best_payload["fingerprints"],
        "architecture": {
            "model_family": LOCKED_HCTT_CONFIG.model_family,
            "model_identifier": LOCKED_HCTT_CONFIG.model_identifier,
            "parameter_summary": model.parameter_summary(),
        },
        "checkpoints": {
            "best": {
                "local_path": str(best_path),
                "size_bytes": int(best_path.stat().st_size),
                "sha256": best_sha256,
                "epoch": int(best_payload["epoch"]),
                "global_step": int(best_payload["global_step"]),
                "val_loss": float(best_payload["val_loss"]),
                "git_tracked": False,
                "recommended_storage": "Durable object storage (e.g., S3/GCS bucket with SHA-256 checksum & version lock)",
            },
            "last": {
                "local_path": str(last_path),
                "size_bytes": int(last_path.stat().st_size),
                "sha256": last_sha256,
                "epoch": int(last_payload["epoch"]),
                "global_step": int(last_payload["global_step"]),
                "val_loss": float(last_payload["val_loss"]),
                "git_tracked": False,
                "recommended_storage": "Durable object storage (e.g., S3/GCS bucket with SHA-256 checksum & version lock)",
            },
        },
    }

    return {
        "status": "HCTT256_FIRST_RUN_DIAGNOSTIC_COMPLETE",
        "governance": {
            "evaluation_split": "val_only",
            "calib_accessed": False,
            "test_accessed": False,
            "final_holdout_accessed": False,
            "training_or_grad_updates_executed": False,
            "simulator_rollouts_executed": False,
        },
        "task_stratified_hctt_eval": task_hctt_eval,
        "b1_b4_val_comparison": b1_b4_val,
        "sys_id_diagnostics": sys_id_diag,
        "contact_mode_diagnostics": contact_diag,
        "ood_and_uncertainty_audit": ood_diag,
        "objective_and_utilization_audit": {
            **objective_audit,
            "module_mean_adamw_exp_avg_sq": module_opt_activity,
        },
        "artifact_manifest": artifact_manifest,
    }
