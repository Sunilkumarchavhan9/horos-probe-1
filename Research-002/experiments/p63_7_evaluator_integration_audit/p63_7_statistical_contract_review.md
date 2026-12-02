# P63.7 — Statistical Contract Review

**Base Commit:** `d356ce9` (`origin/main`)  
**Sources:** `statistical_bootstrap.py`, `evaluator.py`, `contracts.py`, P63.5 & P63.6 audit docs

---

## 1. Review of Statistical Contract Elements

- **Episode-level cluster resampling:** Each episode (`episode_id`) is resampled intact with replacement; repeated selection multiplies its `5x5` confusion matrix in the replicate aggregate.
- **Stratified sampling assumptions:** Within each predeclared metadata stratum (`strata_map`), $N_s$ episodes are drawn with replacement. Valid provided strata reflect predeclared evaluation groups (e.g. `task:stratum:regime`), never post-hoc labels.
- **Source-cluster independence:** Enforced via optional `source_cluster_id` (`validate_cluster_independence`); statistical validity for real cohorts is conditional on unique `seed` / `source_cluster_id` per episode.
- **Rare and absent operational modes:** Fixed `[0, 1, 2, 3, 4]` class set; zero-support classes score `0.0` (when `2*TP+FP+FN == 0`) and are explicitly disclosed in `zero_support_classes_in_sample` and `absent_class_disclosure`.
- **Percentile confidence intervals & Monte Carlo uncertainty:** `LCB95` = `5th` percentile (`method="linear"`), `n_bootstrap = 10_000` (binomial quantile rank SE $\sigma_p \approx 0.002179$).
- **Single-episode strata & degenerate distributions:** $N_s = 1$ strata contribute zero within-stratum variance; identical episodes yield zero-width intervals (`ci95_lower == lcb95 == ci95_upper`).

---

## 2. Explicit Distinction of Reported Quantities

| Metric / Field | Definition & Statistical Role |
|---|---|
| **`point_estimate`** | Pooled `macro_f1_all_5` computed on the original unresampled aggregate $5 \times 5$ confusion matrix. |
| **`[ci95_lower, ci95_upper]`** | Two-sided $95\%$ percentile bootstrap interval (`2.5th` to `97.5th` percentiles of $B$ episode-cluster replicates). |
| **`lcb95`** | One-sided $95\%$ lower confidence bound (`5th` percentile of $B$ episode-cluster replicates). |
| **`per_class[mode].support`** | Total **timestep** count for `mode` in the original aggregate confusion matrix. |
| **`episodes_with_class[mode]`** | Number of distinct **episodes** containing at least one ground-truth timestep of `mode`. |
| **`n_unique_source_clusters`** | Number of distinct **source clusters** (`source_cluster_id`, e.g., simulator seeds) verified across the evaluated episodes. |

---

## 3. Sufficiency for Future Benchmark Acceptance Decisions

`statistical_bootstrap.py` + `HCTTReadOnlyEvaluator.evaluate_mode_bootstrap` are **mathematically sufficient** to compute reproducible episode-level `LCB95` once:
1. `evaluate_hctt` / `evaluate_final_holdout` are wired to pass `(sample_id, stratum, seed)` into `evaluate_mode_bootstrap` (`IMPLEMENTATION_REQUIRED`),
2. `D-02` is signed off (`PENDING_HUMAN_SIGN_OFF`), and
3. An authorized evaluation cohort exists (`NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`).

**No statistical threshold (`0.800`, `0.850`, or `0.85`) has been evaluated or passed.**
