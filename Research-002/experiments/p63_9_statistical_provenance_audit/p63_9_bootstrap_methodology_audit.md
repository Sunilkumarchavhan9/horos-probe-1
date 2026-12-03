# P63.9 — Bootstrap Methodology Audit

**Sources:** `statistical_bootstrap.py`, `evaluator.py`, `contracts.py`

---

## 1. Independent Verification of Methodology Elements

| Element | Audit Result | Notes |
|---|---|---|
| Episode-level resampling | **VERIFIED** | `resample_stratified_episode_indices` samples whole-episode indices with replacement; repeated draws multiply episode CMs. |
| Metadata-only stratification | **VERIFIED** | `build_episode_records_from_target_loader` builds `f"{task}:{stratum}:{regime}"` solely from predeclared metadata, never labels/predictions. |
| Fixed 5-class `macro_f1_all_5` | **VERIFIED** | `[0, 1, 2, 3, 4]` from aggregate $5 \times 5$ confusion matrix; never averages per-episode F1s. |
| `LCB95` & quantile method | **VERIFIED** | `np.percentile(..., 5.0, method="linear")` on $B = 10{,}000$ replicates (`sigma_p ≈ 0.002179`). |
| Reproducibility | **VERIFIED** | Deterministic `np.random.default_rng(seed)` with `seed >= 0` enforced (`ContractViolationError` on negative seed). |
| Zero-support / absent class | **VERIFIED** | Zero-support modes score `0.0`, are included in 5-class mean, and are disclosed in `zero_support_classes_in_sample` & `absent_class_disclosure`. |
| Unequal episode lengths | **VERIFIED** | Longer episodes contribute proportionally more timesteps to aggregate CM. |
| Duplicate episode & shared cluster rejection | **VERIFIED** | `validate_episode_records` rejects duplicate `episode_id`; `validate_cluster_independence` rejects shared `source_cluster_id`; `build_episode_records_from_target_loader` rejects shared `canonical_episode_id` / `provenance_hash`. |
| Timestep vs. episode vs. source counts | **VERIFIED_WITH_CAVEAT** | `per_class[m].support` & `n_timesteps` reflect **window-timestep evaluations** (overlapping sliding windows in `evaluate_hctt`), whereas `n_episodes` & `n_unique_source_clusters` count distinct episodes/seeds. |
| Pooled point estimate vs. `LCB95` | **VERIFIED** | `point_estimate` and `lcb95` are strictly separated; pooled timestep metrics are never presented as `LCB95`. |
