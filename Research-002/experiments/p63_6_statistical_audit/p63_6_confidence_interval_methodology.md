# P63.6 — Confidence Interval Methodology & Monte Carlo Stability

**Base Commit:** `7d2e03c` (`origin/main`)  
**Audited Method:** `compute_percentile_confidence_bounds` (`method="linear"`, `n_bootstrap=10_000`)  
**Audit Classification:** **`PASS_WITH_ASSUMPTIONS`**

---

## 1. Conceptual Comparison of Bootstrap Interval Methods

| Method | Mechanism | Suitability for Bounded, Discrete `macro_f1_all_5` | Additional Requirements / Risks |
|---|---|---|---|
| **Percentile Bootstrap (Implemented)** | `5th` percentile (`LCB95`) and `[2.5th, 97.5th]` of empirical bootstrap distribution (`method="linear"`) | **Appropriate baseline** for bounded `[0, 1]`, non-smooth ratio statistics (`macro_f1_all_5`); range-preserving (`[0, 1]`), no variance-of-variance estimation needed | Assumes approximate pivot/symmetry; can have slight under-coverage in very small samples ($N < 20$ episodes) or strongly skewed discrete distributions |
| **BCa (Bias-Corrected & Accelerated)** | Adjusts percentile endpoints using bias-correction $z_0$ and jackknife acceleration $\hat{a}$ | Useful when estimator has strong skewness or median bias | Requires $N$-fold **leave-one-episode-out jackknife** within strata; when replicates have discrete jumps (e.g., rare mode absent -> `-0.20` jump), $z_0$ and $\hat{a}$ can become unstable or degenerate (`0/0` if jackknife values tie) |
| **Studentized ($t$-bootstrap)** | Pivots $(\hat{\theta}^* - \hat{\theta}) / \widehat{\text{SE}}^*$ | **Not recommended here**: requires nested inner bootstrap for $\widehat{\text{SE}}^*$ (costly) and can violate `[0, 1]` bounds | Can produce impossible bounds (`< 0` or `> 1`) for bounded F1 |

**Audit Conclusion:** Keeping percentile bootstrap in P63.5/P63.6 is statistically justified; BCa should **not** be added blindly without verifying non-degenerate jackknife behavior on real evaluation cohorts.

---

## 2. Sufficiency of $B = 10{,}000$ & Monte Carlo Uncertainty at the 5th Percentile

For a quantile at probability $p = 0.05$ estimated from $B = 10{,}000$ independent Monte Carlo replicates:
- The binomial standard error of the empirical quantile rank is:
  $$\sigma_p = \sqrt{\frac{p(1 - p)}{B}} = \sqrt{\frac{0.05 \times 0.95}{10{,}000}} \approx 0.002179$$
- Thus, $95\%$ of Monte Carlo realizations of the $5\text{th}$ percentile fall within the order-statistic rank interval:
  $$p \pm 1.96\,\sigma_p = [0.0457,\; 0.0543] \quad (\text{ranks } 457 \text{ to } 543 \text{ out of } 10{,}000)$$
- For anticipated Stage 4 evaluation sample sizes ($N \approx 100\text{--}240$ episodes), $B = 10{,}000$ keeps Monte Carlo quantile rank jitter within $\pm 0.43$ percentage points of the exact $5\text{th}$ percentile, which is small relative to episode-sampling uncertainty.
- Fixed deterministic `seed` ensures exact bit-level reproducibility across runs.
