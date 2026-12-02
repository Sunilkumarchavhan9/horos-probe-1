# P63.5 — Synthetic Validation Report

**Test Suite:** `Research-002/tests/test_p63_5_episode_bootstrap.py`  
**Fixture Policy:** **100% synthetic in-memory episodes only.** No HOROS datasets, checkpoints, models, or holdout files were accessed.

> **Important Epistemic Statement:** Passing synthetic validation verifies only the mathematical correctness, determinism, stratification, and input validation of the statistical estimator. **Synthetic validation does NOT establish model performance** and does **NOT** authorize training or real-dataset evaluation.

---

## 1. Synthetic Coverage Matrix

| Scenario | Test Function | What Was Verified |
|---|---|---|
| 1. Hand-calculated CM | `test_hand_calculated_confusion_matrix_and_pooled_macro_f1` | Exact `5x5` confusion matrix matches hand calculation |
| 2. Pooled vs mean-episode F1 | `test_hand_calculated_confusion_matrix_and_pooled_macro_f1` | Aggregate CM `macro_f1_all_5` matches `(2/3+2/3+1+2/3+2/3)/5 = 11/15` and differs from mean episode F1 (`11/30`) |
| 3. Repeated cluster multiplicity | `test_repeated_episode_selection_contributes_multiple_times` | Drawing episode `0` three times yields `3 * cm_once` |
| 4. Episode vs timestep resampling | `test_episode_level_vs_timestep_level_resampling` | Within-episode correlated labels remain intact as clusters; replicates hit `0.2` and `0.0` |
| 5. Stratification preservation | `test_stratification_preservation` | Every replicate preserves exact stratum episode counts (`2` `peg_in_hole`, `2` `compliant_prelift`) |
| 6. Reproducibility & seed sensitivity | `test_reproducibility_and_seed_sensitivity` | Same seed produces bit-identical replicates & `lcb95`; different seed produces distinct replicates |
| 7. Rare mode representation | `test_rare_mode_representation_and_replicate_with_absent_class` | Tracks `episodes_with_class` accurately |
| 8. Replicate with absent class | `test_rare_mode_representation_and_replicate_with_absent_class` | Replicates omitting rare mode `4` score `F1_4 = 0.0` (`macro_f1_all_5 = 0.8`) |
| 9. Class absent from original sample | `test_class_absent_from_original_sample_disclosed` | Mode `4` disclosed in `zero_support_classes_in_sample` and `absent_class_disclosure`, scored `0.0` |
| 10. Single-episode edge case | `test_single_episode_edge_case` | `n_episodes=1` yields `lcb95 == point_estimate`, `bootstrap_std == 0.0` |
| 11. Invalid labels | `test_invalid_labels_rejected` | Out-of-range (`5`, `-1`), float, and bool labels raise `ContractViolationError` |
| 12. Misaligned lengths & empty input | `test_misaligned_lengths_and_empty_inputs_rejected` | Misaligned `y_true`/`y_pred`, empty arrays, and empty episode lists raise `ContractViolationError` |
| 13. Invalid / inconsistent strata | `test_invalid_strata_and_inconsistent_episode_strata_rejected` | Whitespace strata, conflicting strata for one `episode_id`, and `n_bootstrap=0` raise `ContractViolationError` |
| 14. LCB95 ordering & interpolation | `test_percentile_lcb95_ordering_and_interpolation` | `ci95_lower <= lcb95 <= bootstrap_median <= ci95_upper` and exact `np.percentile(..., 5.0, method="linear")` |
| 15. Evaluator wrapper integration | `test_evaluator_static_wrapper_accepts_records_and_flat_arrays` | `HCTTReadOnlyEvaluator.evaluate_mode_bootstrap` produces identical results for `records` and flat arrays |

---

## 2. Known Statistical Limitations

1. **Percentile bootstrap vs. BCa:** Small-sample or heavily skewed discrete cluster counts may have slight coverage bias under percentile bootstrap (`method="linear"`); BCa is not yet implemented.
2. **Single-episode stratum (`N_s = 1`):** Resampling `1` episode with replacement from a 1-episode stratum has zero within-stratum variance.
3. **Label-absent replicates:** When a rare mode appears in very few episodes, bootstrap replicates omitting that mode score `0.0` on that mode, widening `LCB95` downward (conservative behavior).
