# P63.4.3 — Statistical Readiness Gaps

**Base Commit:** `40c5eb8` (`origin/main`)  
**Source Audited:** `Research-002/src/world_model_vnext/evaluator.py` (`_compute_multiclass_f1`, lines 98–134)  
**Governance:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `D-02 = PENDING_HUMAN_SIGN_OFF`

---

## 1. Current Evaluator Capability vs. Claim Boundary

In `Research-002/src/world_model_vnext/evaluator.py`, `_compute_multiclass_f1` computes:
- `macro_f1_all_5` (exposed in report output as `mode_macro_f1_all_5`),
- `macro_f1_present_modes`, and
- `per_class` (`mode_id`, `support`, `precision`, `recall`, `f1`) for operational modes `0..4`.

**Critical Epistemic Statement:**  
`HCTTReadOnlyEvaluator` currently computes **pooled timestep point estimates** only. Pooled timestep metrics treat correlated consecutive timesteps within an episode as independent observations and **do not establish episode-level stratified bootstrap confidence intervals**. Accordingly, **no $\text{LCB}_{95\%}$ claim for `macro_f1_all_5` has been demonstrated or can be produced by the current evaluator.**

---

## 2. Work Required Before Any $\text{LCB}_{95\%}$ Claim Is Permissible

Before an $\text{LCB}_{95\%}$ gate (`0.800` mandatory / `0.850` stretch under D-02) can be evaluated or claimed, the following must be designed, implemented, and tested in a future authorized code phase:

1. **Episode-Level Stratified Cluster Bootstrap Methodology:**
   - Resample **episodes** (not individual timesteps or overlapping windows) with replacement, stratified by task (`peg_in_hole`, `compliant_prelift`) and split/topology where applicable.
   - Aggregate all timesteps belonging to each sampled episode into the bootstrap replicate confusion matrix before computing `macro_f1_all_5`.
   - Use a specified, fixed replicate count (e.g., $B = 10{,}000$) and compute the one-sided $95\%$ lower confidence bound (e.g., $5\text{th}$ percentile of the bootstrap distribution, or BCa if specified).
2. **Class-Wise Support and F1 Reporting for Modes 0–4:**
   - Always report `per_class` `support`, `precision`, `recall`, and `f1` for all 5 operational modes (`0: Free`, `1: FirstContact`, `2: Sticking`, `3: Sliding`, `4: Impact`) alongside `macro_f1_all_5`, so rare transient modes (`Mode 1`, `Mode 4`) cannot be masked by majority modes.
3. **Explicit Treatment of Absent Classes:**
   - If a bootstrap replicate (or evaluation split) has `support == 0` for any mode in `0..4`, preserve the `_compute_multiclass_f1` rule (`f1 = 0.0` in `all_f1s`, included in the 5-mode mean) and flag the zero-support occurrence explicitly rather than omitting the class or inflating `macro_f1_present_modes`.
4. **Reproducibility and Confidence-Interval Reporting:**
   - Fix and record the bootstrap PRNG seed, `B`, stratification keys, episode count `N_episodes`, pooled point estimate, bootstrap mean/median, and `[LCB95, UCB95]` in the evaluator JSON output.
5. **Relevant Evaluator Tests:**
   - Add unit tests verifying deterministic seeded bootstrap output, episode-level (not timestep-level) resampling, preservation of zero-support = `0.0` penalty inside replicates, and exact schema of the CI fields—without altering locked thresholds in `contracts.py` until D-02 is signed off.

---

## 3. Scoped Follow-Up Recommendation

- **Do not implement in P63.4.3** (documentation-only milestone).
- After human sign-off on **D-02**, schedule a dedicated, narrowly scoped code milestone (e.g., `P63.5` or `P64.0`) to add `compute_episode_stratified_bootstrap_ci` to `evaluator.py` with unit tests, keeping `contracts.py` thresholds locked until D-02 is explicitly approved.
