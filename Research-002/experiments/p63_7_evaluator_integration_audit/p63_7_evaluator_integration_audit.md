# P63.7 — Evaluator Integration Audit

**Base Commit:** `d356ce9` (`origin/main`, including merged PR #71 / P63.6)  
**Modules Audited:** `statistical_bootstrap.py`, `evaluator.py`, `contracts.py`, `dataset.py`, `target_loader.py`, `runner.py`  
**Governance:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED` | `D-01..D-07 = PENDING_HUMAN_SIGN_OFF`

---

## 1. Verification Checklist (Items 1–9)

| Check | Status | Evidence |
|---|---|---|
| 1. Bootstrap evaluator exposed through `HCTTReadOnlyEvaluator` | **VERIFIED** | `HCTTReadOnlyEvaluator.evaluate_mode_bootstrap(...)` static method (`evaluator.py:935-968`) delegates to `group_episodes_from_arrays` and `evaluate_episode_stratified_bootstrap`. |
| 2. Existing evaluator interfaces remain backward compatible | **VERIFIED** | `evaluate_hctt`, `evaluate_final_holdout`, `evaluate_strict_vs_masked`, and `evaluate_persistence_and_const_vel_baselines` retain identical signatures and outputs. |
| 3. Class labels & fixed 5-class definition consistent | **VERIFIED** | `SUPPORTED_OPERATIONAL_MODE_IDS` (`contracts.py:115`) and `OPERATIONAL_MODE_CLASS_IDS` (`statistical_bootstrap.py:27`) both resolve to `(0, 1, 2, 3, 4)` (`Free`, `FirstContact`, `Sticking`, `Sliding`, `Impact`). |
| 4. Confusion matrices use correct class ordering | **VERIFIED** | Both `_compute_multiclass_f1` and `compute_episode_confusion_matrix` order rows/columns `(0, 1, 2, 3, 4)` and produce identical `macro_f1_all_5` point estimates. |
| 5. Episode identifiers & source-cluster metadata preserved | **VERIFIED_WITH_GAP** | `EpisodeClassificationRecord` preserves `episode_id`, `stratum`, and optional `source_cluster_id`; `AuditTargetLoader` provides `sample_id`, `seed`, `task`, `stratum`, `regime` (`target_loader.py:40-54`), **but** `evaluate_hctt` does not yet automatically wire these fields into `evaluate_mode_bootstrap`. |
| 6. Strata constructed consistently | **VERIFIED_WITH_ASSUMPTIONS** | `validate_strata` enforces non-empty metadata strata in sorted key order; Stage 3.4 `splits.py:78` uses `(task, stratum, sub_regime)`. Callers must pass predeclared metadata strata, not label-dependent strata. |
| 7. Invalid inputs fail explicitly | **VERIFIED** | `ContractViolationError` raised on empty input, misaligned lengths, non-integer/out-of-range labels, negative `seed`, `n_bootstrap < 1`, empty/inconsistent strata, and partial/shared `source_cluster_id`. |
| 8. Reproducibility metadata in statistical results | **VERIFIED** | Output includes `n_bootstrap`, `seed`, `quantile_method`, `resampling_unit`, `n_episodes`, `n_timesteps`, `n_strata`, `strata_episode_counts`, `independence_metadata_verified`, `n_unique_source_clusters`. |
| 9. No accidental path to evaluate sealed holdout data | **VERIFIED** | `evaluate_mode_bootstrap` is purely in-memory with zero filesystem/dataset I/O; `dataset.py`, `target_loader.py`, `evaluator.py`, and `runner.py` enforce `CompromisedHoldoutError`, `HoldoutIneligibleError`, and `DurableHoldoutLock`. |

---

## 2. Identified Integration Gaps

1. **Report-Level Auto-Wiring (`IMPLEMENTATION_REQUIRED`):** `evaluate_hctt`, `evaluate_strict_vs_masked`, and `evaluate_final_holdout` in `evaluator.py` still emit only pooled timestep `_compute_multiclass_f1` point estimates (`contact_mode_metrics`). They do not yet automatically aggregate per-episode predictions by `(sample_id, seed, task:stratum:regime)` to populate `evaluate_mode_bootstrap(...)` in the main benchmark report.
2. **Threshold Lock (`PENDING_HUMAN_SIGN_OFF`):** `contracts.py:156` retains `contact_mode_macro_f1_min = 0.85` (point estimate) until `D-02` (`0.800` mandatory / `0.850` stretch $\text{LCB}_{95\%}$) is signed off by the human decision-maker.
