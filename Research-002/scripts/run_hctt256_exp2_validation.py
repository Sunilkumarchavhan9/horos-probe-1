"""Read-only post-training scientific evaluation for HCTT-256 Experiment 2.

Evaluates frozen Experiment 1 (`v1/best.pt`) and Experiment 2 (`v2_1_resume_01/best.pt`)
plus frozen Phase 3.4 baselines (B1, B2, B3) on the identical allowlisted Stage 3
validation split (`stage34_episode_split_manifest.json`).

Strictly read-only: zero training, zero backward passes, zero optimizer updates,
zero calibration/test/holdout access, and SHA-256 invariance verified before and after.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-002" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from world_model_vnext.contracts import (  # noqa: E402
    LOCKED_HCTT_CONFIG,
    OPERATIONAL_MODE_NAMES,
    HCTTArchitectureConfig,
)
HORIZONS = LOCKED_HCTT_CONFIG.prediction_horizons
from world_model_vnext.dataset import HCTTTemporalDataset, split_batch_inputs_and_targets  # noqa: E402
from world_model_vnext.diagnostic_analysis import _confusion_matrix_5x5, _group_regression_stats  # noqa: E402
from world_model_vnext.evaluator import (  # noqa: E402
    HCTTReadOnlyEvaluator,
    _compute_auroc,
    _compute_calibration_metrics,
    _compute_multiclass_f1,
    _compute_r2,
    _safe_corr,
)
from world_model_vnext.hctt import HCTTWorldModel  # noqa: E402
from world_model_vnext.target_loader import AuditTargetLoader  # noqa: E402
from world_model_vnext.trainer import HCTTTrainingConfig, compute_split_sha256, evaluate_b1_b4_validation  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_aurc(uncertainty: np.ndarray, error: np.ndarray) -> Optional[float]:
    """Area Under Risk-Coverage Curve (lower is better; risk = error)."""
    u = np.asarray(uncertainty, dtype=np.float64)
    e = np.asarray(error, dtype=np.float64)
    if u.size < 2 or not (np.all(np.isfinite(u)) and np.all(np.isfinite(e))):
        return None
    order = np.argsort(u, kind="mergesort")
    sorted_err = e[order]
    cum_risk = np.cumsum(sorted_err) / np.arange(1, len(sorted_err) + 1, dtype=np.float64)
    return round(float(np.mean(cum_risk)), 6)


def _metric_delta(
    base_val: Optional[float],
    new_val: Optional[float],
    *,
    lower_is_better: bool,
) -> Dict[str, Any]:
    if base_val is None or new_val is None:
        return {"base": base_val, "new": new_val, "abs_diff": None, "pct_improvement": None}
    diff = float(new_val) - float(base_val)
    if abs(float(base_val)) < 1e-12:
        pct = None
    elif lower_is_better:
        pct = round((float(base_val) - float(new_val)) / abs(float(base_val)) * 100.0, 2)
    else:
        pct = round((float(new_val) - float(base_val)) / abs(float(base_val)) * 100.0, 2)
    return {
        "base": round(float(base_val), 6),
        "new": round(float(new_val), 6),
        "abs_diff": round(diff, 6),
        "pct_improvement": pct,
    }


def _episode_bootstrap_ci(
    ep_values: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 3402026,
) -> Dict[str, Any]:
    arr = np.asarray(ep_values, dtype=np.float64)
    if arr.size == 0:
        return {"n_episodes": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    rng = np.random.default_rng(seed)
    means = np.empty(n_bootstrap, dtype=np.float64)
    n = arr.size
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        means[b] = float(np.mean(arr[idx]))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n_episodes": int(n),
        "mean": round(float(np.mean(arr)), 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
    }


def _collect_granular_model_diagnostics(
    *,
    model: HCTTWorldModel,
    val_ds_prelift: HCTTTemporalDataset,
    val_ds_pih: HCTTTemporalDataset,
    audit_loader: AuditTargetLoader,
    batch_size: int = 32,
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 3402026,
) -> Dict[str, Any]:
    """Single read-only pass over both validation task datasets for granular failure & CI analysis."""
    win_tasks: List[str] = []
    win_strata: List[str] = []
    win_regimes: List[str] = []
    win_sample_ids: List[str] = []
    win_true_mu: List[float] = []
    win_pred_mu: List[float] = []
    win_true_mass: List[float] = []
    win_pred_mass: List[float] = []
    win_unc1: List[float] = []
    win_trust: List[float] = []
    win_err1: List[float] = []
    win_state_unc_phys: List[float] = []
    win_wrench_unc_phys: List[float] = []
    win_wrench_err1: List[float] = []

    step_true_m: List[int] = []
    step_pred_m: List[int] = []
    step_tasks: List[str] = []
    step_strata: List[str] = []
    step_probs_all: List[np.ndarray] = []

    ep_state_sq_errs: Dict[str, Dict[int, List[float]]] = {
        "compliant_prelift": defaultdict(list),
        "peg_in_hole": defaultdict(list),
    }
    ep_wrench_sq_errs: Dict[str, Dict[int, List[float]]] = {
        "compliant_prelift": defaultdict(list),
        "peg_in_hole": defaultdict(list),
    }
    # Map (task, sample_id) -> horizon -> list of sq errors
    per_ep_state: Dict[Tuple[str, str], Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    per_ep_wrench: Dict[Tuple[str, str], Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))

    horizon_indices = [h - 1 for h in HORIZONS]

    with torch.no_grad():
        for task_name, ds in (("compliant_prelift", val_ds_prelift), ("peg_in_hole", val_ds_pih)):
            for batch in ds.iter_homogeneous_batches(batch_size=batch_size, task=task_name, shuffle=False):
                mi, st = split_batch_inputs_and_targets(batch)
                at = audit_loader.get_batch_targets(
                    batch["sample_ids"],
                    batch["anchor_steps"],
                    st["future_mask"],
                    horizon=LOCKED_HCTT_CONFIG.max_future_horizon,
                )
                out = model(**mi)
                B = len(batch["sample_ids"])
                pred_mu = out["pred_friction_mu"].numpy()
                pred_mass = out["pred_mass_kg"].numpy()
                true_mu = at["target_mu"].numpy()
                true_mass = at["target_mass"].numpy()
                unc1 = out["pred_uncertainty_total"][:, 0].numpy()
                trust = out["pred_epistemic_trust_score"].numpy()
                pred_s = out["pred_next_states"].numpy()
                targ_s = st["target_next_states"].numpy()
                pred_w = out["pred_next_wrenches"].numpy()
                targ_w = st["target_next_wrenches"].numpy()
                f_mask = st["future_mask"].numpy().astype(bool)

                state_logvar1 = out["pred_state_logvar"][:, 0, :].numpy()
                wrench_logvar1 = out["pred_wrench_logvar"][:, 0, :].numpy()
                state_unc1_phys = np.mean(np.exp(0.5 * np.clip(state_logvar1, -10.0, 6.0)), axis=-1)
                wrench_unc1_phys = np.mean(np.exp(0.5 * np.clip(wrench_logvar1, -10.0, 6.0)), axis=-1)

                err1 = np.linalg.norm(pred_s[:, 0, :] - targ_s[:, 0, :], axis=-1)
                w_err1 = np.linalg.norm(pred_w[:, 0, :] - targ_w[:, 0, :], axis=-1)

                for i in range(B):
                    sid = str(batch["sample_ids"][i])
                    win_tasks.append(task_name)
                    win_strata.append(str(at["strata"][i]))
                    win_regimes.append(str(at["regimes"][i]))
                    win_sample_ids.append(sid)
                    win_true_mu.append(float(true_mu[i]))
                    win_pred_mu.append(float(pred_mu[i]))
                    win_true_mass.append(float(true_mass[i]))
                    win_pred_mass.append(float(pred_mass[i]))
                    win_unc1.append(float(unc1[i]))
                    win_trust.append(float(trust[i]))
                    win_err1.append(float(err1[i]))
                    win_state_unc_phys.append(float(state_unc1_phys[i]))
                    win_wrench_unc_phys.append(float(wrench_unc1_phys[i]))
                    win_wrench_err1.append(float(w_err1[i]))

                    for h, h_idx in zip(HORIZONS, horizon_indices):
                        if f_mask[i, h_idx]:
                            s_mse = float(np.mean((pred_s[i, h_idx] - targ_s[i, h_idx]) ** 2))
                            w_mse = float(np.mean((pred_w[i, h_idx] - targ_w[i, h_idx]) ** 2))
                            per_ep_state[(task_name, sid)][h].append(s_mse)
                            per_ep_wrench[(task_name, sid)][h].append(w_mse)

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
                            step_probs_all.append(p_probs[i, h_idx])

    for (t_name, _sid), h_map in per_ep_state.items():
        for h, vals in h_map.items():
            ep_state_sq_errs[t_name][h].append(float(np.mean(vals)))
    for (t_name, _sid), h_map in per_ep_wrench.items():
        for h, vals in h_map.items():
            ep_wrench_sq_errs[t_name][h].append(float(np.mean(vals)))

    episode_bootstrap_cis: Dict[str, Any] = {}
    for t_name in ("compliant_prelift", "peg_in_hole"):
        episode_bootstrap_cis[t_name] = {
            f"state_mse_H{h}": _episode_bootstrap_ci(
                ep_state_sq_errs[t_name][h], n_bootstrap=n_bootstrap, seed=bootstrap_seed
            )
            for h in HORIZONS
        }
        episode_bootstrap_cis[t_name]["wrench_mse_H1"] = _episode_bootstrap_ci(
            ep_wrench_sq_errs[t_name][1], n_bootstrap=n_bootstrap, seed=bootstrap_seed
        )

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
    w_s_unc = np.array(win_state_unc_phys)
    w_w_unc = np.array(win_wrench_unc_phys)
    w_w_err = np.array(win_wrench_err1)

    sys_id_diag: Dict[str, Any] = {
        "overall": {
            "friction": _group_regression_stats(w_tmu, w_pmu),
            "mass": _group_regression_stats(w_tmass, w_pmass),
        },
        "by_task": {},
        "by_task_and_regime": {},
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
        if t_name == "peg_in_hole" and np.std(w_tmass[m_t]) < 1e-9:
            sys_id_diag["by_task"][t_name]["mass"]["r2_status"] = "UNAVAILABLE_CONSTANT_TARGET_0.35KG"
        for rg_val in sorted(set(w_regime[m_t].tolist())):
            m_tr = m_t & (w_regime == rg_val)
            sys_id_diag["by_task_and_regime"][f"{t_name}__{rg_val}"] = {
                "friction": _group_regression_stats(w_tmu[m_tr], w_pmu[m_tr]),
                "mass": _group_regression_stats(w_tmass[m_tr], w_pmass[m_tr]),
            }

    s_true = np.array(step_true_m, dtype=np.int64)
    s_pred = np.array(step_pred_m, dtype=np.int64)
    s_task = np.array(step_tasks)
    s_stratum = np.array(step_strata)
    s_probs = np.stack(step_probs_all, axis=0) if step_probs_all else np.zeros((0, 5), dtype=np.float64)

    contact_diag: Dict[str, Any] = {
        "overall": {
            "confusion_matrix_5x5": _confusion_matrix_5x5(s_true, s_pred),
            "metrics": _compute_multiclass_f1(s_true, s_pred),
            "calibration": _compute_calibration_metrics(s_probs, s_true),
        },
        "by_task": {},
        "by_task_and_stratum": {},
        "unsupported_modes_disclosure": {
            "mode_5_Jamming": "ZERO_SUPPORT_IN_STAGE3_3_DATASET",
            "mode_6_Release": "ZERO_SUPPORT_IN_STAGE3_3_DATASET",
        },
    }
    for t_name in ("compliant_prelift", "peg_in_hole"):
        m_t = s_task == t_name
        contact_diag["by_task"][t_name] = {
            "confusion_matrix_5x5": _confusion_matrix_5x5(s_true[m_t], s_pred[m_t]),
            "metrics": _compute_multiclass_f1(s_true[m_t], s_pred[m_t]),
            "calibration": _compute_calibration_metrics(s_probs[m_t], s_true[m_t]),
        }
        for st_val in sorted(set(s_stratum[m_t].tolist())):
            m_ts = m_t & (s_stratum == st_val)
            contact_diag["by_task_and_stratum"][f"{t_name}__{st_val}"] = {
                "metrics": _compute_multiclass_f1(s_true[m_ts], s_pred[m_ts]),
            }

    # Low-uncertainty / high-error failure cases (bottom 25% uncertainty, top 10% H1 error)
    q25_unc = float(np.percentile(w_unc1, 25)) if w_unc1.size else 0.0
    q90_err = float(np.percentile(w_err1, 90)) if w_err1.size else 0.0
    low_unc_high_err_mask = (w_unc1 <= q25_unc) & (w_err1 >= q90_err)

    ood_labels = (w_stratum != "nominal").astype(np.int64)
    uncertainty_diag: Dict[str, Any] = {
        "conformal_status": {
            "trust_calibrated": bool(model.trust_calibrated.item()),
            "conformal_coverage": "UNCALIBRATED_PRETRAINING",
        },
        "overall": {
            "n_windows": int(w_unc1.size),
            "aurc_total_unc_vs_err1": _compute_aurc(w_unc1, w_err1),
            "aurc_state_phys_unc_vs_err1": _compute_aurc(w_s_unc, w_err1),
            "aurc_wrench_phys_unc_vs_w_err1": _compute_aurc(w_w_unc, w_w_err),
            "ood_auroc_total_unc": _compute_auroc(w_unc1, ood_labels),
            "ood_auroc_1_minus_trust": _compute_auroc(1.0 - w_trust, ood_labels),
            "state_phys_unc_error_corr": _safe_corr(w_s_unc, w_err1),
            "wrench_phys_unc_error_corr": _safe_corr(w_w_unc, w_w_err),
            "low_unc_high_err_count": int(np.sum(low_unc_high_err_mask)),
            "low_unc_high_err_tasks": {
                t: int(np.sum(low_unc_high_err_mask & (w_task == t)))
                for t in ("compliant_prelift", "peg_in_hole")
            },
        },
        "by_task": {},
    }
    for t_name in ("compliant_prelift", "peg_in_hole"):
        m_t = w_task == t_name
        uncertainty_diag["by_task"][t_name] = {
            "n_windows": int(np.sum(m_t)),
            "ood_auroc_total_unc": _compute_auroc(w_unc1[m_t], ood_labels[m_t]),
            "ood_auroc_state_phys_unc": _compute_auroc(w_s_unc[m_t], ood_labels[m_t]),
            "ood_auroc_wrench_phys_unc": _compute_auroc(w_w_unc[m_t], ood_labels[m_t]),
            "aurc_state_phys_unc_vs_err1": _compute_aurc(w_s_unc[m_t], w_err1[m_t]),
            "state_phys_unc_error_corr": _safe_corr(w_s_unc[m_t], w_err1[m_t]),
            "wrench_phys_unc_error_corr": _safe_corr(w_w_unc[m_t], w_w_err[m_t]),
        }

    return {
        "episode_bootstrap_cis": episode_bootstrap_cis,
        "sys_id_diag": sys_id_diag,
        "contact_diag": contact_diag,
        "uncertainty_diag": uncertainty_diag,
    }


def _evaluate_single_hctt_checkpoint(
    *,
    ckpt_path: Path,
    val_ds_all: HCTTTemporalDataset,
    val_ds_prelift: HCTTTemporalDataset,
    val_ds_pih: HCTTTemporalDataset,
    audit_loader: AuditTargetLoader,
    batch_size: int = 32,
    n_bootstrap: int = 1000,
) -> Dict[str, Any]:
    sha_before = _sha256_file(ckpt_path)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch_dict = payload.get("arch_config")
    arch_cfg = HCTTArchitectureConfig(**arch_dict) if isinstance(arch_dict, dict) else LOCKED_HCTT_CONFIG

    model = HCTTWorldModel(arch_cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    evaluator = HCTTReadOnlyEvaluator(audit_loader)
    task_eval = {
        "compliant_prelift": evaluator.evaluate_hctt(model, val_ds_prelift, batch_size=batch_size),
        "peg_in_hole": evaluator.evaluate_hctt(model, val_ds_pih, batch_size=batch_size),
        "aggregate": evaluator.evaluate_hctt(model, val_ds_all, batch_size=batch_size),
    }
    granular = _collect_granular_model_diagnostics(
        model=model,
        val_ds_prelift=val_ds_prelift,
        val_ds_pih=val_ds_pih,
        audit_loader=audit_loader,
        batch_size=batch_size,
        n_bootstrap=n_bootstrap,
    )
    sha_after = _sha256_file(ckpt_path)
    if sha_before != sha_after:
        raise RuntimeError(f"Checkpoint mutated during read-only evaluation: {ckpt_path}")

    return {
        "checkpoint_path": str(ckpt_path),
        "sha256_before": sha_before,
        "sha256_after": sha_after,
        "epoch": int(payload["epoch"]),
        "global_step": int(payload["global_step"]),
        "val_loss": float(payload["val_loss"]),
        "objective_version": payload.get("objective_version", "v1"),
        "objective_sha256": payload.get("objective_sha256"),
        "config_sha256": payload.get("config_sha256"),
        "task_eval": task_eval,
        "granular": granular,
    }


def _build_comparison_summary(
    *,
    exp1_res: Dict[str, Any],
    exp2_res: Dict[str, Any],
    baselines: Dict[str, Any],
) -> Dict[str, Any]:
    comp: Dict[str, Any] = {"by_task": {}, "aggregate": {}}
    for task in ("compliant_prelift", "peg_in_hole"):
        e1 = exp1_res["task_eval"][task]
        e2 = exp2_res["task_eval"][task]
        b3 = baselines[task]["B3"]
        task_cmp: Dict[str, Any] = {
            "state_mse_exp2_vs_exp1": {},
            "state_mse_exp2_vs_b3": {},
            "wrench_mse_exp2_vs_exp1": {},
        }
        for h in HORIZONS:
            hk = f"H_{h}"
            task_cmp["state_mse_exp2_vs_exp1"][hk] = _metric_delta(
                e1["horizon_metrics"][hk]["state_mse"],
                e2["horizon_metrics"][hk]["state_mse"],
                lower_is_better=True,
            )
            task_cmp["state_mse_exp2_vs_b3"][hk] = _metric_delta(
                b3["horizon_metrics"][hk]["state_mse"],
                e2["horizon_metrics"][hk]["state_mse"],
                lower_is_better=True,
            )
            task_cmp["wrench_mse_exp2_vs_exp1"][hk] = _metric_delta(
                e1["horizon_metrics"][hk]["wrench_mse"],
                e2["horizon_metrics"][hk]["wrench_mse"],
                lower_is_better=True,
            )
        task_cmp["contact_macro_f1_exp2_vs_exp1"] = _metric_delta(
            e1["contact_mode_metrics"]["macro_f1_all_5"],
            e2["contact_mode_metrics"]["macro_f1_all_5"],
            lower_is_better=False,
        )
        task_cmp["contact_macro_f1_exp2_vs_b3"] = _metric_delta(
            b3["contact_mode_metrics"].get("macro_f1_all_5", b3["contact_mode_metrics"].get("macro_f1")),
            e2["contact_mode_metrics"]["macro_f1_all_5"],
            lower_is_better=False,
        )
        task_cmp["friction_r2_exp2_vs_exp1"] = _metric_delta(
            e1["sysid_friction"]["r2"],
            e2["sysid_friction"]["r2"],
            lower_is_better=False,
        )
        if task == "compliant_prelift":
            task_cmp["mass_r2_exp2_vs_exp1"] = _metric_delta(
                e1["sysid_mass"]["r2"],
                e2["sysid_mass"]["r2"],
                lower_is_better=False,
            )
        else:
            task_cmp["mass_r2_exp2_vs_exp1"] = {"status": "UNAVAILABLE_CONSTANT_TARGET_0.35KG"}
        task_cmp["ood_auroc_exp2_vs_exp1"] = _metric_delta(
            e1["ood_auroc"],
            e2["ood_auroc"],
            lower_is_better=False,
        )
        comp["by_task"][task] = task_cmp

    agg1 = exp1_res["task_eval"]["aggregate"]
    agg2 = exp2_res["task_eval"]["aggregate"]
    comp["aggregate"] = {
        "contact_macro_f1_exp2_vs_exp1": _metric_delta(
            agg1["contact_mode_metrics"]["macro_f1_all_5"],
            agg2["contact_mode_metrics"]["macro_f1_all_5"],
            lower_is_better=False,
        ),
        "friction_r2_exp2_vs_exp1": _metric_delta(
            agg1["sysid_friction"]["r2"],
            agg2["sysid_friction"]["r2"],
            lower_is_better=False,
        ),
        "ood_auroc_exp2_vs_exp1": _metric_delta(
            agg1["ood_auroc"],
            agg2["ood_auroc"],
            lower_is_better=False,
        ),
    }
    return comp


def run_exp2_post_training_validation(
    *,
    exp1_best_ckpt: Path,
    exp2_best_ckpt: Path,
    exp2_last_ckpt: Path,
    exp2_training_report_path: Path,
    exp1_config_path: Path,
    exp2_config_path: Path,
    production_root: Path,
    split_manifest_path: Path,
    phase34_checkpoint_root: Path,
    batch_size: int = 32,
    n_bootstrap: int = 1000,
    baseline_eval_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Runs complete read-only Experiment 2 vs Experiment 1 & B1-B3 validation."""
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    val_ids = list(split_manifest["splits"]["val"]["sample_ids"])
    val_sha = compute_split_sha256(val_ids)

    cfg1 = HCTTTrainingConfig.from_json(exp1_config_path)
    cfg2 = HCTTTrainingConfig.from_json(exp2_config_path)
    if val_sha != cfg1.expected_val_split_sha256 or val_sha != cfg2.expected_val_split_sha256:
        raise ValueError(
            f"Validation split SHA-256 mismatch: manifest={val_sha}, "
            f"exp1={cfg1.expected_val_split_sha256}, exp2={cfg2.expected_val_split_sha256}"
        )

    exp2_last_sha_before = _sha256_file(exp2_last_ckpt)
    exp2_train_report = json.loads(exp2_training_report_path.read_text(encoding="utf-8"))

    # Strictly allowlist ONLY Stage 3 validation split
    val_ds_all = HCTTTemporalDataset(production_root / "training", allowed_sample_ids=val_ids)
    val_ds_prelift = HCTTTemporalDataset(
        production_root / "training", task_filter="compliant_prelift", allowed_sample_ids=val_ids
    )
    val_ds_pih = HCTTTemporalDataset(
        production_root / "training", task_filter="peg_in_hole", allowed_sample_ids=val_ids
    )
    audit_loader = AuditTargetLoader(production_root, allowed_sample_ids=val_ids)

    exp1_res = _evaluate_single_hctt_checkpoint(
        ckpt_path=exp1_best_ckpt,
        val_ds_all=val_ds_all,
        val_ds_prelift=val_ds_prelift,
        val_ds_pih=val_ds_pih,
        audit_loader=audit_loader,
        batch_size=batch_size,
        n_bootstrap=n_bootstrap,
    )
    exp2_res = _evaluate_single_hctt_checkpoint(
        ckpt_path=exp2_best_ckpt,
        val_ds_all=val_ds_all,
        val_ds_prelift=val_ds_prelift,
        val_ds_pih=val_ds_pih,
        audit_loader=audit_loader,
        batch_size=batch_size,
        n_bootstrap=n_bootstrap,
    )

    eval_b_fn = baseline_eval_fn or evaluate_b1_b4_validation
    baselines = eval_b_fn(
        val_ds=val_ds_all,
        audit_loader=audit_loader,
        checkpoint_root=phase34_checkpoint_root,
        condition="M0_passive",
        batch_size=64,
    )

    exp2_last_sha_after = _sha256_file(exp2_last_ckpt)
    if exp2_last_sha_before != exp2_last_sha_after:
        raise RuntimeError(f"exp2 last.pt mutated during read-only evaluation: {exp2_last_ckpt}")

    comparison = _build_comparison_summary(exp1_res=exp1_res, exp2_res=exp2_res, baselines=baselines)

    return {
        "evaluation_status": "READ_ONLY_VALIDATION_COMPLETE",
        "dataset_verification": {
            "split_manifest_path": str(split_manifest_path),
            "n_val_episodes": len(val_ids),
            "n_prelift_episodes": len(val_ds_prelift.episodes),
            "n_pih_episodes": len(val_ds_pih.episodes),
            "n_total_windows": len(val_ds_all),
            "val_split_sha256": val_sha,
            "calib_test_holdout_accessed": False,
        },
        "exp2_training_report_audit": {
            "experiment_id": exp2_train_report.get("experiment_id"),
            "run_id": exp2_train_report.get("run_id"),
            "selected_checkpoint_epoch": exp2_train_report.get("selected_checkpoint_epoch"),
            "best_val_loss": exp2_train_report.get("best_val_loss"),
            "authorization_consumed_at_utc": exp2_train_report.get("authorization_consumed_at_utc"),
            "resume_provenance": exp2_train_report.get("resume_provenance"),
            "history_len": len(exp2_train_report.get("history", [])),
            "final_epoch_record": exp2_train_report.get("history", [None])[-1],
            "v2_1_standalone_loss_audit_status": (
                "UNAVAILABLE_WITHOUT_TRAIN_NORM_STATS_PROVENANCE_NOT_COMPARED_TO_V1_LOCKED_LOSS"
            ),
        },
        "checkpoint_integrity": {
            "exp1_best_sha256_before": exp1_res["sha256_before"],
            "exp1_best_sha256_after": exp1_res["sha256_after"],
            "exp2_best_sha256_before": exp2_res["sha256_before"],
            "exp2_best_sha256_after": exp2_res["sha256_after"],
            "exp2_last_sha256_before": exp2_last_sha_before,
            "exp2_last_sha256_after": exp2_last_sha_after,
            "all_unchanged": True,
        },
        "exp1": exp1_res,
        "exp2": exp2_res,
        "baselines_b1_b4": baselines,
        "comparison": comparison,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="HOROS PROBE-1 HCTT-256 Exp2 Read-Only Validation")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT
        / "Research-002"
        / "experiments"
        / "hctt256_second_training"
        / "diagnostics"
        / "hctt256_exp2_validation_diagnostic.json",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args()

    result = run_exp2_post_training_validation(
        exp1_best_ckpt=REPO_ROOT
        / "Research-002"
        / "experiments"
        / "hctt256_first_training"
        / "checkpoints"
        / "v1"
        / "best.pt",
        exp2_best_ckpt=REPO_ROOT
        / "Research-002"
        / "experiments"
        / "hctt256_second_training"
        / "checkpoints"
        / "v2_1_resume_01"
        / "best.pt",
        exp2_last_ckpt=REPO_ROOT
        / "Research-002"
        / "experiments"
        / "hctt256_second_training"
        / "checkpoints"
        / "v2_1_resume_01"
        / "last.pt",
        exp2_training_report_path=REPO_ROOT
        / "Research-002"
        / "experiments"
        / "hctt256_second_training"
        / "runs"
        / "v2_1_resume_01"
        / "training_report.json",
        exp1_config_path=REPO_ROOT
        / "Research-002"
        / "experiments"
        / "hctt256_first_training"
        / "hctt256_training_config.json",
        exp2_config_path=REPO_ROOT
        / "Research-002"
        / "experiments"
        / "hctt256_second_training"
        / "hctt256_experiment2_config_candidate.json",
        production_root=REPO_ROOT / "Research-002" / "experiments" / "stage3_production",
        split_manifest_path=REPO_ROOT
        / "Research-002"
        / "experiments"
        / "stage3_production"
        / "stage34_episode_split_manifest.json",
        phase34_checkpoint_root=REPO_ROOT / "Research-002" / "checkpoints" / "phase3_4",
        batch_size=args.batch_size,
        n_bootstrap=args.n_bootstrap,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("EXP2_VALIDATION_COMPLETE:", args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
