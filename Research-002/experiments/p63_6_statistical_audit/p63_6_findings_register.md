# P63.6 — Independent Statistical Audit Findings Register

**Base Commit:** `7d2e03c` (`origin/main`)  
**Governance:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED` | `D-01..D-07 = PENDING_HUMAN_SIGN_OFF`

---

## Audit Findings

| ID | Area | Classification | Finding & Resolution |
|---|---|---|---|
| **F-01** | Aggregate Confusion Matrix & `macro_f1_all_5` | **`PASS`** | Correctly computes `macro_f1_all_5` from the aggregate $5 \times 5$ confusion matrix across `[0..4]`, scores zero-support classes as `0.0`, and never averages per-episode F1s. |
| **F-02** | Stratified Within-Cluster Resampling & Determinism | **`PASS`** | Resamples whole episodes with replacement within predeclared metadata strata (`sorted(strata_map.keys())`) using `np.random.default_rng(seed)`. |
| **F-03** | Rare / Absent Class Disclosure | **`PASS`** | Discloses `zero_support_classes_in_sample`, `episodes_with_class`, and `per_class` support/F1 without silently omitting modes. |
| **F-04** | Episode Independence Metadata (`source_cluster_id`) | **`PASS_WITH_ASSUMPTIONS`** | Non-holdout Stage 3.4/3.5 manifests show `0` shared seeds, but `EpisodeClassificationRecord` lacked `source_cluster_id` enforcement for future cohorts. **Narrow fix applied:** added optional `source_cluster_id` and `validate_cluster_independence(..., require_source_cluster_id=False)`. |
| **F-05** | Negative Seed & Generator Input Handling | **`NEEDS_CORRECTION` (Resolved)** | `_validate_int_scalar(seed, "seed")` allowed `seed < 0` (crashing with `ValueError` inside `default_rng`), and `validate_episode_records` did not materialize non-sequence iterables. **Narrow fix applied:** enforced `minimum=0` on `seed` and `list(records)` materialization. |
| **F-06** | Percentile Bootstrap ($B = 10{,}000$) & MC Stability | **`PASS_WITH_ASSUMPTIONS`** | Percentile bootstrap (`method="linear"`) is appropriate for bounded `[0, 1]` discrete F1, with MC rank SE $\sigma_p \approx 0.002179$ at $B=10{,}000$; small-sample ($N < 20$) or single-episode strata remain sensitive to rare-class draws. |
| **F-07** | Real-Dataset & Holdout Qualification | **`BLOCKED_BY_MISSING_EVIDENCE`** | No real model evaluation or `final_holdout/` inspection occurred; `N = 240` blind holdout does not yet exist (`NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`); `D-01`–`D-07` remain `PENDING_HUMAN_SIGN_OFF`. |
