# P63.6 — Synthetic Statistical Stress Validation

**Test Suite:** `Research-002/tests/test_p63_6_statistical_stress.py`  
**Fixture Policy:** Synthetic in-memory episodes only. No real HOROS datasets, checkpoints, models, or holdout data accessed.

---

## Stress-Test Coverage Matrix

| Stress Condition | Test Function | Verified Behavior |
|---|---|---|
| 1. Cluster dependence vs. timestep resampling | `test_stress_cluster_dependence_wider_ci_than_timestep_bootstrap` | Cluster bootstrap CI width is $> 2\times$ wider than invalid timestep bootstrap on correlated episodes |
| 2. Unequal episode lengths | `test_stress_unequal_episode_lengths_aggregate_cm_weighting` | Longer episodes weight aggregate CM proportionally (`11` support, `F1 = 2/12`) |
| 3. Severe class imbalance & rare stratum concentration | `test_stress_severe_class_imbalance_and_rare_stratum_concentration` | Predeclared strata preserve rare-mode stratum representation (`strata_episode_counts`) |
| 4. One-episode stratum (`N_s = 1`) | `test_stress_one_episode_stratum_zero_within_stratum_variance` | `bootstrap_std = 0.0`, `lcb95 == point_estimate == ci95_upper` |
| 5. Empty-class replicates & degenerate distribution | `test_stress_empty_class_replicates_and_degenerate_distribution` | Missing-class replicate scores `0.8` (`F1_4=0.0`); identical episodes yield zero-width CI |
| 6. Deterministic quantile & Monte Carlo variability | `test_stress_deterministic_quantile_and_mc_variability` | Exact linear interpolation (`0.05` on `[0..1]`); `std(LCB95)` across seeds is smaller at `B=10,000` than `B=200` |
| 7. Missing/invalid independence metadata, negative seed, generator input | `test_stress_invalid_or_missing_independence_metadata_and_negative_seed` | Enforces `source_cluster_id` uniqueness, rejects partial/shared clusters and `seed=-1` with `ContractViolationError`, and safely consumes generator inputs |
