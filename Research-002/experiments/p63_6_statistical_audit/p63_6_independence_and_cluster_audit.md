# P63.6 — Statistical Independence and Cluster Audit

**Base Commit:** `7d2e03c` (`origin/main`)  
**Audited Modules:** `Research-002/src/world_model_vnext/statistical_bootstrap.py`, `splits.py`, `dataset.py`  
**Governance:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

---

## 1. Are Episodes Genuinely Independent Sampling Units?

**Audit Classification:** **`PASS_WITH_ASSUMPTIONS`** (conditional on verified unique simulator `seed` / `source_cluster_id` per episode).

### Potential Sources of Dependence Investigated
1. **Shared simulator seeds:** In `splits.py` (`build_episode_split_manifest`), Stage 3.4 explicitly tracks `seed` per episode and enforces `0` shared seeds across `train/val/calib/test`. In P63.4.2 (`stage35_final_split_manifest.json`), non-holdout partitions (`train/val/calib/exploratory_baseline_quarantined/legacy_short_horizon_preserved`) and `prelift_long` also showed `0` duplicate `sample_id`s and `0` shared seeds.
2. **Multiple episodes from one generated scenario / shared initial conditions / repeated trajectories:** Neither `EpisodeArrayRecord` (`dataset.py`) nor the P63.5 `EpisodeClassificationRecord` originally carried or validated `seed` or `scenario_id`. If a future dataset (e.g., closed-loop rollouts, multi-trial perturbations from a shared initial state, or HCTT-N / GR00T-G1 trajectories) generates multiple episodes from the same `seed` or `scenario_id`, resampling `episode_id`s independently would **understate cluster variance**.
3. **Dataset cohort and task effects:** Stage 3.4 `splits.py:78` stratifies by `(task, stratum, sub_regime)` (6 strata + Prelift Regime A/B parity). Stratifying only by `(task, cohort)` is coarser when `sub_regime` or difficulty strata exist; therefore, the predeclared `stratum` string should encode `(task, cohort, sub_regime)` when available.

---

## 2. Required Metadata & Narrow P63.6 Correction

- **Required Metadata to Establish Independence:** Each evaluation episode must carry a non-empty `source_cluster_id` (e.g., unique simulator `seed` or `scenario_id`) alongside `episode_id` and predeclared `stratum`.
- **Conditional Validity:** Because `final_test` / `final_holdout/` was not inspected and future evaluation cohorts (e.g. `N=240` blind holdout) do not yet exist, **episode-level statistical independence is conditional** on `source_cluster_id` uniqueness.
- **Narrow Code Addition (`statistical_bootstrap.py`):** Added optional `source_cluster_id: Optional[str] = None` to `EpisodeClassificationRecord` and `validate_cluster_independence(records, require_source_cluster_id=False)` (wired into `evaluate_episode_stratified_bootstrap`). When `source_cluster_id` is supplied (or `require_source_cluster_id=True`), shared `source_cluster_id` across distinct `episode_id`s raises `ContractViolationError`, forcing higher-level cluster aggregation rather than silent under-coverage.
