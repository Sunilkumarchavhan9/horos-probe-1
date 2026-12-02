# P63.5 — Implementation Audit (`statistical_bootstrap.py` & `evaluator.py`)

**Base Commit:** `8cf9f90` (`origin/main`)  
**Modules Added / Updated:**
- `Research-002/src/world_model_vnext/statistical_bootstrap.py` (new)
- `Research-002/src/world_model_vnext/evaluator.py` (`HCTTReadOnlyEvaluator.evaluate_mode_bootstrap` static wrapper added; existing methods & `contracts.py` thresholds untouched)

---

## 1. Implemented Reusable Components (`statistical_bootstrap.py`)

| Responsibility | Symbol | Behavior |
|---|---|---|
| Input array validation | `validate_mode_arrays` | Enforces 1D non-empty integer arrays, aligned lengths, and values in `{0, 1, 2, 3, 4}` (rejects floats, bools, out-of-range labels) |
| Episode CM | `compute_episode_confusion_matrix` | Computes `5x5` `int64` confusion matrix per episode |
| Episode cluster | `EpisodeClassificationRecord` | Frozen dataclass validating `episode_id`, `stratum`, arrays, and precomputing `confusion_matrix` |
| Flat-array grouping | `group_episodes_from_arrays` | Groups `(episode_ids, strata, y_true, y_pred)` into episode clusters; fails on inconsistent strata per `episode_id` |
| Stratum validation | `validate_strata` | Validates non-empty strata and returns sorted `stratum -> [episode_indices]` mapping |
| Cluster aggregation | `aggregate_confusion_matrices` | Sums episode confusion matrices with multiplicity (repeated episode draws contribute multiple times) |
| Per-class & Macro-F1 | `compute_per_class_f1_from_confusion_matrix`, `compute_macro_f1_from_confusion_matrix` | Computes `support`, `precision`, `recall`, `f1` for `[0..4]` and unweighted `macro_f1_all_5` (zero-support = `0.0` when `2*TP+FP+FN == 0`) |
| Stratified resampling | `resample_stratified_episode_indices`, `generate_bootstrap_macro_f1_distribution` | Draws `N_s` episodes with replacement per stratum `s` using `np.random.default_rng(seed)`; default `n_bootstrap = 10_000` |
| Percentile bounds | `compute_percentile_confidence_bounds` | Computes `lcb95` (5th percentile), `ci95_lower` (2.5th), `ci95_upper` (97.5th), `bootstrap_mean`, `bootstrap_median`, `bootstrap_std` using `method="linear"` |
| End-to-end report | `evaluate_episode_stratified_bootstrap` | Returns structured JSON-serializable report separating `point_estimate` from bootstrap uncertainty and disclosing `zero_support_classes_in_sample` |

---

## 2. Backward Compatibility & Governance Compliance

- Existing `HCTTReadOnlyEvaluator` methods (`evaluate_hctt`, `evaluate_final_holdout`, `evaluate_strict_vs_masked`, `evaluate_persistence_and_const_vel_baselines`) are preserved unchanged.
- `contracts.py` (`BENCHMARK_ACCEPTANCE_TARGETS`) is untouched; neither `0.800` nor `0.850` is hardcoded or approved.
- No model training, checkpoint loading, real dataset access, or holdout inspection occurs.
