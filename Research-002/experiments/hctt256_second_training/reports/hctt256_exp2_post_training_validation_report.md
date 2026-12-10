# HOROS PROBE-1 — HCTT-256 Experiment 2 Post-Training Scientific Evaluation Report

**Final Scientific Decision:** `EXPERIMENT2_IMPROVES_SELECTED_METRICS`  
**Evaluation Status:** `READ_ONLY_VALIDATION_COMPLETE`  
**Experiment:** `hctt256_stage3_exp2_objective_v2_1` (`v2_1_resume_01/best.pt`, epoch 40)  
**Validation Split:** Stage 3 `val` (`100` episodes: `50` `compliant_prelift`, `50` `peg_in_hole`, `2,500` windows; `val_split_sha256 = abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e`)  
**Diagnostic JSON:** `Research-002/experiments/hctt256_second_training/diagnostics/hctt256_exp2_validation_diagnostic.json`  
**Evaluation Script:** `Research-002/scripts/run_hctt256_exp2_validation.py`

---

## 1. Executive Summary

Experiment 2 (`hctt256_objective_v2.1`) completed all 40 epochs (`1..10` in `task-41641`, `11..40` in `AUTH-HCTT256-STAGE3-EXP2-RESUME-01`), reaching `best_val_loss = 0.915655` at epoch 40. In strictly read-only evaluation on the identical 100-episode Stage 3 validation split:

- **Versus Frozen Baselines (B1–B3):** Experiment 2 outperforms B1, B2, and B3 by **80.7%–81.6% state MSE reduction** on `compliant_prelift` (H5–H20) and **97.2%–98.3% state MSE reduction** on `peg_in_hole` (H1–H20), with **+152.6%** (`0.7773` vs `0.3077`) and **+523.7%** (`0.6281` vs `0.1007`) higher contact-mode Macro-F1.
- **Versus Experiment 1 (`v1/best.pt`, epoch 39):**
  - **Improved:** Aggregate friction $R^2$ (`0.3331` $\to$ `0.4902`, `+47.2%`; `compliant_prelift` `0.4797` $\to$ `0.5959`, `peg_in_hole` `0.0893` $\to$ `0.3117`), `compliant_prelift` H1–H5 wrench MSE (`-31.1%` at H1), `FirstContact` F1 (`0.5887` $\to$ `0.6711`), probability calibration ECE (`0.1042` $\to$ `0.0681`), and within-task OOD AUROC (`compliant_prelift` `0.5747` $\to$ `0.6985`; `peg_in_hole` `0.7559` $\to$ `0.8167`).
  - **Regressed:** State-trajectory MSE worsened substantially on both tasks (`compliant_prelift` H1 `0.00485` $\to$ `0.06619`; `peg_in_hole` H1 `5.3901` $\to$ `42.8573`, H20 `9.5998` $\to$ `134.2201`), and `peg_in_hole` `Sliding` (Mode 3) F1 collapsed (`0.4954` $\to$ `0.1928`) due to over-prediction of `Impact` and `FirstContact` under capped inverse-frequency class weights.

---

## 2. Training Run Verification

Verified from `Research-002/experiments/hctt256_second_training/runs/v2_1_resume_01/training_report.json`:
- **Run ID / Authorization ID:** `AUTH-HCTT256-STAGE3-EXP2-RESUME-01` (`consumed_at_utc = 2026-12-09T11:24:07.741838Z`)
- **Resume Provenance:** Continued from `task-41641` epoch 10 (`global_step = 6,580`, `initial_best_epoch = 6`, `initial_best_val_loss = 5.153099`).
- **Completed Schedule:** `30` resumed epochs (`11` through `40`); epoch 11 `train_loss = 7.049664`, `val_loss = 5.979142`; epoch 40 `lr = 1e-05`, `train_loss = 0.864242`, `val_loss = 0.915655`.
- **Selected Checkpoint:** Epoch `40`, `global_step = 26,320`, `objective_sha256 = ecde6ba912e83e5aae6fa4a49a50c4e4d0928994edb226c4e467c7ec1e8a5b95`.
- **Objective Loss Audit Note:** Experiment 1's `LOCKED_HCTT_CONFIG` objective is not comparable to Experiment 2's `v2.1` objective. Total validation loss (`2.0123` vs `0.9157`) is never compared as an apples-to-apples metric. Standalone post-hoc `v2.1` component loss decomposition is marked `UNAVAILABLE_WITHOUT_TRAIN_NORM_STATS_PROVENANCE_NOT_COMPARED_TO_V1_LOCKED_LOSS` because train-only `normalization_stats` and `class_weights` are not serialized inside `training_report.json`.

---

## 3. Checkpoint Integrity

All frozen checkpoints were SHA-256 verified before and after evaluation with zero mutation:

| Artifact | SHA-256 (Before & After) | Epoch | Global Step |
|---|---|---|---|
| Exp 1 `v1/best.pt` | `66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221` | `39` | `21,372` |
| Exp 2 `v2_1_resume_01/best.pt` | `9117fcde10debc247f43491f11289d488aefa20fe70a0efe8d352fbb64cd7cff` | `40` | `26,320` |
| Exp 2 `v2_1_resume_01/last.pt` | `446f55329965a3a80cfb81f178d5b5599a1fc17279980e20c0c3071b3c80bae9` | `40` | `26,320` |

---

## 4. Dataset and Validation Split Fingerprints

- **Manifest:** `Research-002/experiments/stage3_production/stage34_episode_split_manifest.json`
- **Allowlisted Episodes:** `100` validation episodes (`50` `compliant_prelift`, `50` `peg_in_hole`), `2,500` windows (`1,000` `compliant_prelift`, `1,500` `peg_in_hole`).
- **Validation Split SHA-256:** `abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e` (exact match across manifest, Exp 1 config, and Exp 2 config).
- **Sealed Splits:** `calib`, `test`, and quarantined holdouts were never opened (`calib_test_holdout_accessed = false`).

---

## 5. Experiment 1 vs. Experiment 2 Comparison

| Metric | Task | HCTT v1 | HCTT v2.1 | Abs Diff | % Improvement |
|---|---|---:|---:|---:|---:|
| State MSE (H1) | `compliant_prelift` | `0.004850` | `0.066188` | `+0.061338` | `-1264.70%` |
| State MSE (H5) | `compliant_prelift` | `0.000948` | `0.030513` | `+0.029565` | `-3118.67%` |
| State MSE (H20) | `compliant_prelift` | `0.005382` | `0.157933` | `+0.152551` | `-2834.47%` |
| Wrench MSE (H1) | `compliant_prelift` | `0.007847` | `0.005408` | `-0.002439` | **`+31.08%`** |
| State MSE (H1) | `peg_in_hole` | `5.390134` | `42.857266` | `+37.467132` | `-695.11%` |
| State MSE (H5) | `peg_in_hole` | `6.653066` | `65.103368` | `+58.450302` | `-878.55%` |
| State MSE (H20) | `peg_in_hole` | `9.599768` | `134.220066` | `+124.620298` | `-1298.16%` |
| Wrench MSE (H1) | `peg_in_hole` | `0.088393` | `0.088124` | `-0.000269` | `+0.30%` |
| Contact Macro-F1 (5-class) | `compliant_prelift` | `0.7745` | `0.7773` | `+0.0028` | `+0.36%` |
| Contact Macro-F1 (5-class) | `peg_in_hole` | `0.6649` | `0.6281` | `-0.0368` | `-5.53%` |
| Contact Macro-F1 (5-class) | `aggregate` | `0.8331` | `0.8182` | `-0.0149` | `-1.79%` |
| Friction $R^2$ | `compliant_prelift` | `0.4797` | `0.5959` | `+0.1162` | **`+24.22%`** |
| Friction $R^2$ | `peg_in_hole` | `0.0893` | `0.3117` | `+0.2224` | **`+249.05%`** |
| Friction $R^2$ | `aggregate` | `0.3331` | `0.4902` | `+0.1571` | **`+47.16%`** |
| Mass $R^2$ | `compliant_prelift` | `0.4447` | `0.4471` | `+0.0024` | `+0.54%` |
| OOD AUROC | `compliant_prelift` | `0.5747` | `0.6985` | `+0.1238` | **`+21.54%`** |
| OOD AUROC | `peg_in_hole` | `0.7559` | `0.8167` | `+0.0608` | **`+8.04%`** |
| OOD AUROC | `aggregate` | `0.6667` | `0.6458` | `-0.0209` | `-3.13%` |

---

## 6. B1 / B2 / B3 / B4 Baseline Comparison

Evaluated on the identical 100 validation episodes (`wrench_mse`, `friction_r2`, `mass_r2` are `NOT_SUPPORTED` on B1–B3):

| Task | Model | H1 State MSE | H5 State MSE | H20 State MSE | Contact Macro-F1 |
|---|---|---:|---:|---:|---:|
| `compliant_prelift` | B1 | `0.083581` | `0.422413` | `9.307256` | `0.3160` |
| `compliant_prelift` | B2 | `0.067781` | `0.214552` | `1.761409` | `0.3077` |
| `compliant_prelift` | B3 | `0.062780` | `0.157803` | `0.856237` | `0.3077` |
| `compliant_prelift` | **HCTT v2.1** | `0.066188` | **`0.030513`** | **`0.157933`** | **`0.7773`** |
| `peg_in_hole` | B1 | `8082.914476` | `25722.893353` | `557805.520440` | `0.1007` |
| `peg_in_hole` | B2 | `6963.570630` | `17098.702783` | `187208.579702` | `0.1007` |
| `peg_in_hole` | B3 | `2553.280543` | `2495.217249` | `5422.791989` | `0.1007` |
| `peg_in_hole` | **HCTT v2.1** | **`42.857266`** | **`65.103368`** | **`134.220066`** | **`0.6281`** |

- **B4 Limitation:** B4 is a `CONFORMAL_CALIBRATION_ARTIFACT_ONLY` wrapper over B3 (identical trajectory error and mode F1 to B3), not an independent dynamics predictor.

---

## 7 & 8. Task-Specific & Multi-Horizon Metrics

### `compliant_prelift` (1,000 windows)
- **HCTT v1:** H1 State MSE `0.004850` (RMSE `0.069644`), H3 `0.000505` (`0.022479`), H5 `0.000948` (`0.030788`), H10 `0.001635` (`0.040437`), H20 `0.005382` (`0.073364`). Wrench MSE: H1 `0.007847`, H3 `0.015115`, H5 `0.023973`, H10 `0.040040`, H20 `0.090209`.
- **HCTT v2.1:** H1 State MSE `0.066188` (RMSE `0.257271`), H3 `0.059178` (`0.243266`), H5 `0.030513` (`0.174680`), H10 `0.036409` (`0.190812`), H20 `0.157933` (`0.397408`). Wrench MSE: H1 `0.005408`, H3 `0.010890`, H5 `0.022296`, H10 `0.040270`, H20 `0.090468`.

### `peg_in_hole` (1,500 windows)
- **HCTT v1:** H1 State MSE `5.390134` (RMSE `2.321666`), H3 `5.626930` (`2.372115`), H5 `6.653066` (`2.579354`), H10 `8.396569` (`2.897683`), H20 `9.599768` (`3.098349`). Wrench MSE: H1 `0.088393`, H3 `0.076380`, H5 `0.090846`, H10 `0.117594`, H20 `0.061638`.
- **HCTT v2.1:** H1 State MSE `42.857266` (RMSE `6.546546`), H3 `54.572854` (`7.387344`), H5 `65.103368` (`8.068666`), H10 `99.363638` (`9.968131`), H20 `134.220066` (`11.585338`). Wrench MSE: H1 `0.088124`, H3 `0.117654`, H5 `0.124476`, H10 `0.161814`, H20 `0.059694`.

---

## 9. Contact Mode Confusion and Performance

- **Disclosure:** Operational modes 5 (`Jamming`) and 6 (`Release`) have `ZERO_SUPPORT_IN_STAGE3_3_DATASET`.
- **Aggregate Calibration:** Exp 1 `ECE = 0.1042`, `Brier = 0.0939` $\to$ Exp 2 `ECE = 0.0681`, `Brier = 0.0807`.
- **Aggregate Per-Class (Exp 2, 31,000 valid steps):**
  - `Free` (support 6,948): P `0.9832`, R `0.9590`, F1 `0.9709` (Exp 1: `0.9587`)
  - `FirstContact` (support 923): P `0.5441`, R `0.8754`, F1 `0.6711` (Exp 1: `0.5887`)
  - `Sticking` (support 19,215): P `0.9854`, R `0.9578`, F1 `0.9714` (Exp 1: `0.9699`)
  - `Sliding` (support 3,793): P `0.8786`, R `0.8869`, F1 `0.8827` (Exp 1: `0.8844`)
  - `Impact` (support 121): P `0.4526`, R `0.8678`, F1 `0.5949` (Exp 1: `0.7642`)
- **Peg-in-Hole Confusion Matrix (Exp 2, rows=true [Free, FirstContact, Sticking, Sliding, Impact]):**
  - `Free`: `[6613, 222, 18, 33, 12]`
  - `FirstContact`: `[74, 808, 41, 0, 0]`
  - `Sticking`: `[3, 386, 11880, 0, 0]`
  - `Sliding`: `[33, 68, 100, 43, 115]` (severe `Sliding -> Impact/Sticking/FirstContact` confusion)
  - `Impact`: `[4, 1, 0, 11, 35]`

---

## 10. System Identification

- **Friction ($\mu$):**
  - Aggregate (`n=2,500`): Exp 2 $R^2 = 0.4902$, RMSE `0.1083`, MAE `0.0782`, bias `-0.0084`, Pearson $r = 0.7051$, Spearman $\rho = 0.6436$ (Exp 1: $R^2 = 0.3331$, RMSE `0.1238`).
  - `compliant_prelift` (`n=1,000`): $R^2 = 0.5959$, RMSE `0.1111`, Pearson $r = 0.7722$; Regime A $R^2 = 0.8139$; nominal $R^2 = 0.5654$; Regime B constant $\mu=0.60$ (`pred_mean=0.6003`, `rmse=0.004`).
  - `peg_in_hole` (`n=1,500`): $R^2 = 0.3117$, RMSE `0.1063`, Pearson $r = 0.5807$.
- **Mass ($m_{\text{obj}}$):**
  - `compliant_prelift` (`n=1,000`): $R^2 = 0.4471$, RMSE `0.1324`, MAE `0.0856`, bias `-0.0200`, Pearson $r = 0.6820$ (Regime B $R^2 = -1.9985$).
  - `peg_in_hole` (`n=1,500`): Constant target `0.35 kg` (`r2_status = UNAVAILABLE_CONSTANT_TARGET_0.35KG`). Exp 2 predictions became noisy (`pred_mean = 0.3948`, `pred_std = 0.1349`, `rmse = 0.1421` vs Exp 1 `rmse = 0.0040`), pulling aggregate mass $R^2$ to `-0.1532`.
  - **Shortcut correlations:** `task_is_pih_vs_true_mass` $r = -0.4854$, `task_is_pih_vs_pred_mass` $r = -0.2391$ (reduced vs Exp 1, but `peg_in_hole` predictions lost constant-mass stability).

---

## 11. OOD and Uncertainty Analysis

- **Calibration Status:** `trust_calibrated = false`, `conformal_coverage = "UNCALIBRATED_PRETRAINING"` (calibration split not accessed).
- **Overall (`n=2,500`):**
  - `ood_auroc_total_unc = 0.6458`, `ood_auroc_1_minus_trust = 0.6275`
  - `aurc_total_unc_vs_err1 = 0.312583`, `aurc_state_phys_unc_vs_err1 = 0.305684`, `aurc_wrench_phys_unc_vs_w_err1 = 0.091549`
  - Physical state uncertainty vs error: Pearson $r = 0.6505$, Spearman $\rho = 0.7159$; Physical wrench uncertainty vs error: Pearson $r = 0.8207$, Spearman $\rho = 0.3799$.
  - `low_unc_high_err_count = 0` (no bottom-25% uncertainty / top-10% error blind spots).
- **Per-Task:**
  - `compliant_prelift`: `ood_auroc_total_unc = 0.6985`, `ood_auroc_state_phys_unc = 0.7705`, state unc-err $r = 0.9119$.
  - `peg_in_hole`: `ood_auroc_total_unc = 0.8167`, `ood_auroc_state_phys_unc = 0.8008`, state unc-err $r = 0.7298$, wrench unc-err $r = 0.8398$.

---

## 12. Failure Analysis

- **Weakest Task:** `peg_in_hole` (H20 State MSE `134.2201`, Macro-F1 `0.6281`, Friction $R^2 = 0.3117$).
- **Weakest Prediction Horizon:** `H = 20` (`compliant_prelift` State MSE `0.157933`, `peg_in_hole` State MSE `134.220066`).
- **Weakest Operational Mode:** `peg_in_hole` `Sliding` (Mode 3, F1 `0.1928`, recall `0.1198`: 115/359 misclassified as `Impact`, 100 as `Sticking`, 68 as `FirstContact`) followed by `peg_in_hole` `Impact` (Mode 4, F1 `0.3286`, precision `0.2160` due to `Sliding -> Impact` spill).
- **Root Cause:** `v2.1` per-channel standardization + logvar bounds + capped inverse-frequency class weights (`cap=8.0`) shifted gradient emphasis toward rare contact modes and friction identification, improving friction $R^2$, ECE, and within-task OOD AUROC, at the expense of unnormalized physical state-MSE precision and `Sliding`/`Impact` boundary precision.

---

## 13. Statistical Confidence Intervals (1,000 Episode-Cluster Bootstraps)

| Task | Metric | Exp 1 Mean [95% CI] | Exp 2 Mean [95% CI] |
|---|---|---|---|
| `compliant_prelift` | State MSE H1 | `0.004850` `[0.004703, 0.004974]` | `0.066188` `[0.055130, 0.075381]` |
| `compliant_prelift` | State MSE H5 | `0.000948` `[0.000730, 0.001196]` | `0.030513` `[0.026915, 0.033553]` |
| `compliant_prelift` | State MSE H20 | `0.005382` `[0.004057, 0.006840]` | `0.157933` `[0.107400, 0.217606]` |
| `compliant_prelift` | Wrench MSE H1 | `0.007847` `[0.006381, 0.009280]` | **`0.005408` `[0.004663, 0.006280]`** |
| `peg_in_hole` | State MSE H1 | `5.390134` `[2.290133, 9.129516]` | `42.857266` `[31.940508, 56.731419]` |
| `peg_in_hole` | State MSE H5 | `6.653066` `[2.389418, 12.700105]` | `65.103368` `[49.254434, 82.866216]` |
| `peg_in_hole` | State MSE H20 | `9.599768` `[1.679120, 23.626907]` | `134.220066` `[93.080257, 179.312097]` |
| `peg_in_hole` | Wrench MSE H1 | `0.088393` `[0.043841, 0.141664]` | `0.088124` `[0.040092, 0.150231]` |

---

## 14. Model Limitations

1. Uncalibrated conformal intervals (`UNCALIBRATED_PRETRAINING`).
2. Modes 5 (`Jamming`) and 6 (`Release`) untested (`N=0` in Stage 3.3).
3. Stage 3 (`700/100`) validation only — NOT formal Stage 4 (`698/126/126` + `240`-episode blind holdout) or real-robot validation.

---

## 15. Scientific Conclusion

**Status:** `EXPERIMENT2_IMPROVES_SELECTED_METRICS`

Objective `v2.1` achieved substantial gains in friction identification (`0.3331 -> 0.4902`), contact probability calibration (`ECE 0.1042 -> 0.0681`), `FirstContact` recall (`0.5233 -> 0.8754`), and within-task OOD discrimination (`0.6985` / `0.8167`), while beating B1–B3 baselines by 80%–98%. However, it regressed on physical state-trajectory MSE and `peg_in_hole` `Sliding` F1, so it does not satisfy predefined Stage 3 benchmark targets across all axes.

---

## 16. Next Research Recommendations

1. **Rebalance State-Dynamics vs. Focal/SysID Weights:** Increase state-dynamics weight or add a physical-space MSE anchor alongside normalized NLL so `peg_in_hole` state MSE recovers below `v1` (`< 5.39` at H1).
2. **Moderate Inverse-Frequency Class Weight Cap (`cap=8.0 -> 2.5..4.0`):** Reduce `Sliding -> Impact` and `Sticking -> FirstContact` over-triggering in `peg_in_hole`.
3. **Stabilize Mass Head on Quasi-Static / Constant-Mass Episodes:** Condition mass supervision on dynamic acceleration segments ($|\ddot{x}| > 0.05\text{ m/s}^2$) or task-aware regularization.
4. **Stage 4 Readiness:** Do not promote Experiment 2 directly to Stage 4 Gate 4.3; resolve the dynamics-vs-classification trade-off before any Stage 4 (`698/126/126`) training authorization.

---

## 17. Data-Access and Governance Audit

- `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`.
- Zero training, zero `loss.backward()`, zero optimizer updates, zero checkpoint mutations (all SHA-256s verified unchanged before and after).
- Consumed authorizations (`AUTH-HCTT256-STAGE3-EXP2-OBJECTIVE-V2-1` and `AUTH-HCTT256-STAGE3-EXP2-RESUME-01`) remain unmodified and un-reused.
- Calibration, test, quarantined Stage 3.5 holdout, and replacement holdout were never accessed.
