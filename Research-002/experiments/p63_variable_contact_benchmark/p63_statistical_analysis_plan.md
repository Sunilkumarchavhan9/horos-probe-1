# HOROS PROBE-1 — P63.0 Statistical Analysis Plan (SAP)

## 1. Primary Sampling Unit & Aggregation

- **Sampling Unit:** The **episode** is the primary independent sampling unit (avoiding timestep pseudo-replication).
- **Aggregation:** Compute per-episode mean error $\bar{e}_i = \frac{1}{|V_i|} \sum_{t \in V_i} e_{i,t}$ over unpadded valid origin steps $V_i$, then aggregate across $N$ episodes.

## 2. Confidence Intervals & Hypothesis Testing

- **Stratified Cluster Bootstrap:** Episode-level resampling within strata ($B = 10,000$ replicates) to compute two-sided 95% BCa confidence intervals and 95% Lower Confidence Bounds ($\text{LCB}_{95\%}$) per `stage37_statistical_analysis_plan.md`.
- **Gate Evaluation:** Point estimates alone do not pass gates; $\text{LCB}_{95\%}$ must meet the locked threshold under the Stage 3.7 fixed-sequence hierarchical testing protocol ($\alpha = 0.05$).
- **Finite-Sample Conformal Calibration:** Split-conformal rank $k = \lceil (n + 1)(1 - \alpha) \rceil$ requires $n \ge 9$ (marginal $\alpha = 0.10$) and $n \ge 29$ (3-channel Bonferroni joint), with recommended $N_{\text{calib}} = 60$ episodes per pool (`53-p28-world-model-evaluation-protocol.md`).

## 3. Baseline Comparisons & Reproducibility

- **Baselines:** Compare HCTT-N against frozen `B1`–`B4` on identical episode splits and paired seeds.
- **Reproducibility:** Pin random seeds, software/environment versions, `manifest_sha256`, and `checkpoint_sha256`.
- **Epistemic Guardrail:** Synthetic unit-test fixtures verify metric formulas and tensor contracts only; they never constitute empirical or scientific validation.
