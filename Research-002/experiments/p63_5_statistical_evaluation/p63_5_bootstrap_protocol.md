# P63.5 — Episode-Level Stratified Cluster Bootstrap Protocol

**Base Commit:** `8cf9f90` (`origin/main`)  
**Scope:** Statistical protocol for operational-mode `macro_f1_all_5` confidence bounds  
**Governance:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED` | `D-01..D-07 = PENDING_HUMAN_SIGN_OFF`

---

## 1. Purpose and Epistemic Boundary

`HCTTReadOnlyEvaluator` previously computed only **pooled timestep point estimates** for operational-mode `macro_f1_all_5`. Because consecutive timesteps within a rollout episode are strongly temporally correlated, treating timesteps as independent resampling units understates variance and produces invalid confidence bounds.

This protocol defines a deterministic, **episode-level stratified cluster bootstrap** procedure for `macro_f1_all_5` over the fixed operational-mode class set `[0, 1, 2, 3, 4]`.

> **Non-Approval Notice:** Implementing this statistical estimator does **not** establish model performance, does **not** authorize training or real-dataset evaluation, and does **not** approve or hardcode the recommended `0.800` / `0.850` thresholds (`D-02` remains `PENDING_HUMAN_SIGN_OFF`).

---

## 2. Primary Resampling Unit & Stratification Rules

1. **Cluster Unit:** Each **episode** (identified by a unique `episode_id`) is one independent resampling cluster containing its complete sequence of `(y_true, y_pred)` pairs.
2. **Predeclared Strata:** Strata MUST be defined solely from predeclared evaluation-group metadata (e.g., `(task, dataset_cohort)` or explicit `stratum` string).
   - **Prohibition on label-dependent stratification:** Stratifying on observed class labels or rare-mode presence (`y_true`) is prohibited unless explicitly justified, because post-hoc label stratification alters the sampling distribution of class frequencies.
   - Each `episode_id` must belong to exactly one non-empty `stratum`.
3. **Within-Stratum Resampling:**
   - Within each stratum $s$ of size $N_s$ episodes, draw $N_s$ episodes **with replacement** using a deterministic `np.random.Generator` (`np.random.default_rng(seed)`).
   - If an episode is selected $k$ times in a replicate, it contributes its full sequence (i.e., $k$ copies of its episode confusion matrix) to that replicate's aggregate confusion matrix.
   - Timesteps within an episode are **never** resampled independently.

---

## 3. Aggregate Confusion Matrix & Macro-F1 Estimator

1. **Fixed Class Set:** $\mathcal{C} = [0, 1, 2, 3, 4]$ (`Free`, `FirstContact`, `Sticking`, `Sliding`, `Impact`).
   - Any label or prediction outside `{0, 1, 2, 3, 4}` is rejected immediately with `ContractViolationError` / `ValueError`.
2. **Per-Episode & Aggregate Confusion Matrix:**
   - For each episode $e$, precompute its $5 \times 5$ integer confusion matrix $M_e$ over $(y_{\text{true}}, y_{\text{pred}}) \in \{0..4\}^2$.
   - For bootstrap replicate $b$, form the **aggregate confusion matrix**:
     $$M^{(b)} = \sum_{s} \sum_{i=1}^{N_s} M_{e_{s,i}^{(b)}}$$
   - **Important distinction:** Metrics are computed from the **aggregate confusion matrix** $M^{(b)}$, **never** by averaging episode-level F1 scores (which would misweight episode lengths and distort rare-class denominators).
3. **Per-Class F1 & `macro_f1_all_5`:**
   - For each class $c \in \{0, 1, 2, 3, 4\}$:
     $$\text{TP}_c = M_{c,c}, \quad \text{FP}_c = \sum_{r \neq c} M_{r,c}, \quad \text{FN}_c = \sum_{k \neq c} M_{c,k}, \quad \text{support}_c = \sum_{k=0}^4 M_{c,k}$$
     $$\text{F1}_c = \begin{cases} \dfrac{2\,\text{TP}_c}{2\,\text{TP}_c + \text{FP}_c + \text{FN}_c}, & 2\,\text{TP}_c + \text{FP}_c + \text{FN}_c > 0 \\ 0.0, & \text{otherwise} \end{cases}$$
   - **Unweighted 5-class macro-F1:**
     $$\text{macro\_f1\_all\_5} = \frac{1}{5} \sum_{c=0}^{4} \text{F1}_c$$
4. **Absent-Class Convention (P63.4.1 Preserved):**
   - If a class $c \in \{0..4\}$ has `support == 0` (either in the original sample or in a bootstrap replicate), it is **never omitted**; when `2*TP_c + FP_c + FN_c == 0`, its `F1_c = 0.0` enters the 5-class mean.
   - The report MUST explicitly disclose `zero_support_classes_in_sample` and `episodes_with_class` for every class `0..4`.

---

## 4. Percentile Bootstrap Confidence Bounds

- **Replicate Count:** Configurable `n_bootstrap >= 1`, default **`10_000`**.
- **Deterministic Seed:** Explicit `seed: int` (default `42` or caller-specified) passed to `np.random.default_rng(seed)`.
- **Quantile Interpolation:** `np.percentile(..., method="linear")` (standard linear interpolation between order statistics).
- **One-Sided 95% Lower Confidence Bound (`LCB95`):**
  $$\text{LCB}_{95\%} = \text{Percentile}_{5.0}\big(\{\text{macro\_f1\_all\_5}^{(b)}\}_{b=1}^{B},\; \text{method="linear"}\big)$$
- **Two-Sided 95% Interval (Reported Alongside):** `[Percentile_2.5, Percentile_97.5]`.
- **Separation of Point Estimate & Uncertainty:** `point_estimate` (computed on the original unresampled aggregate confusion matrix) and bootstrap summary statistics (`lcb95`, `ci95_lower`, `ci95_upper`, `bootstrap_mean`, `bootstrap_median`, `bootstrap_std`) are reported in distinct fields.

---

## 5. Required Validation & Failure Modes

All inputs must fail fast (`ContractViolationError` / `ValueError`) without silently dropping episodes or timesteps:
- Empty episode sequence or empty timestep arrays.
- Missing or empty `episode_id`, or duplicate `episode_id` with conflicting strata/sequences (or inconsistent episode-level metadata in flat-array grouping).
- Missing or empty `stratum` label.
- Misaligned `y_true` and `y_pred` lengths.
- Non-integer or out-of-range labels/predictions outside `{0, 1, 2, 3, 4}`.
- Invalid `n_bootstrap < 1` or invalid `seed` (`None` or non-integer).
