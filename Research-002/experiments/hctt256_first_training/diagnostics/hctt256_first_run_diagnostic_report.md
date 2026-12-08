# HOROS PROBE-1 — HCTT-256 First Trained Model: Scientific Diagnostic & Error Analysis

**Status:** `HCTT256_FIRST_RUN_DIAGNOSTIC_COMPLETE`  
**Experiment:** `hctt256_stage3_first_training_v1`  
**Selected Checkpoint:** `best.pt` (Epoch `39`, `best_val_loss = 2.0123`, `sha256 = 66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`)  
**Evaluation Scope:** Stage 3 `val` split ONLY (`100` episodes: `50` `compliant_prelift` / `1,000` windows, `50` `peg_in_hole` / `1,500` windows). Zero training, zero gradient updates, zero `calib`/`test`/final-holdout access, zero simulator rollouts.

---

## 1. Task-Stratified HCTT-256 vs Frozen B1–B3 Baselines (Identical `val` Episodes)

| Task | Model | `H_1` State MSE (RMSE) | `H_5` State MSE | `H_20` State MSE | `H_1` Wrench MSE | Macro-F1 (all 5) | OOD AUROC | Unc-Err $r$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `compliant_prelift` | **HCTT-256** | **0.00485** (0.0696) | **0.00095** | **0.00538** | **0.00785** | **0.7745** | 0.5747 (trust: **0.7026**) | **0.5008** |
| `compliant_prelift` | B1 | 0.08358 | 0.42241 | 9.30726 | N/A | 0.3160 | 0.5000 | N/A |
| `compliant_prelift` | B2 | 0.06778 | 0.21455 | 1.76141 | N/A | 0.3077 | 0.0538 | N/A |
| `compliant_prelift` | B3 | 0.06278 | 0.15780 | 0.85624 | N/A | 0.3077 | 0.0215 | N/A |
| `peg_in_hole` | **HCTT-256** | **5.39013** (2.3217) | **6.65307** | **9.59977** | **0.08839** | **0.6649** | **0.7559** | **0.7695** |
| `peg_in_hole` | B1 | 8,082.91 | 25,722.89 | 557,805.52 | N/A | 0.1007 | 0.5000 | N/A |
| `peg_in_hole` | B2 | 6,963.57 | 17,098.70 | 187,208.58 | N/A | 0.1007 | 0.5577 | N/A |
| `peg_in_hole` | B3 | 2,553.28 | 2,495.22 | 5,422.79 | N/A | 0.1007 | 0.5242 | N/A |

*(Valid window counts: `compliant_prelift` `H_1=1000, H_3=900, H_5=800, H_10=550, H_20=50`; `peg_in_hole` `H_1=1500, H_3=1400, H_5=1300, H_10=1050, H_20=550`.)*

---

## 2. Friction & Mass Identification Diagnostics

- **Overall (`n=2,500`):** Friction $R^2 = 0.3331$ (RMSE `0.1238`, bias `-0.0104`, `pred_std = 0.0850` vs `true_std = 0.1516`); Mass $R^2 = 0.5749$ (RMSE `0.0840`, bias `-0.0051`, `pred_std = 0.0862` vs `true_std = 0.1288`).
- **Task-Identity Shortcut Finding:**
  - In `peg_in_hole` (`n=1,500`), object mass is **constant** (`0.35 kg`, `true_std = 0.0`), and `pred_mass` predicts `0.3487 ± 0.0038 kg`. Correlation `task_is_pih_vs_pred_mass` is $\rho = -0.8145$ (stronger than true $\rho = -0.5334$), inflating aggregate Mass $R^2$.
  - Within `compliant_prelift` (`n=1,000`), Mass $R^2 = 0.4447$ and Friction $R^2 = 0.4797$.
- **Nonstationary Regimes:**
  - `compliant_prelift__A` (step friction, `n=100`): Pearson $r = 0.9094$, $R^2 = 0.3006$, bias `+0.0664` (lags step transition).
  - `compliant_prelift__B` (mass ramp, `n=100`, `true_std = 0.0144`): $R^2 = -4.2039$, $\rho = 0.1599$ (model cannot track small within-episode mass drift).
  - `peg_in_hole__nominal` (`n=1,500`): Friction $R^2 = 0.0893$ ($\rho = 0.2157$).

---

## 3. Contact-Mode Classification & Confusion Analysis

- **Aggregate (`n=31,000` valid steps):** Macro-F1 = `0.8331`.
- **Main Failure Patterns (concentrated in `peg_in_hole`, Macro-F1 = `0.6649`):**
  1. **`FirstContact` (`support=923`, F1=`0.5887`):** `232` false negatives predicted as `Free` (`25.1%`) and `208` predicted as `Sticking` (`22.5%`).
  2. **`Impact` (`support=51`, F1=`0.3056`):** `34` predicted as `Sliding` (`66.7%`) and `6` as `Free` (`11.8%`) due to severe class imbalance (`51` vs `12,269` `Sticking`).
  3. **`Sliding` (`support=359`, F1=`0.4954`):** `107` predicted as `Sticking`, `89` as `Free`.
- **Timing & History Effects:** Horizon Macro-F1 degrades monotonically (`H_1 = 0.8784` -> `H_2_5 = 0.8492` -> `H_6_10 = 0.7572` -> `H_11_20 = 0.7299`).

---

## 4. Uncertainty & OOD Audit

- **Classification Confidence Calibration (`val`):** `ECE = 0.1042` (`compliant_prelift` + `peg_in_hole` softmax calibration).
- **Conformal Prediction Coverage:** `UNCALIBRATED_PRETRAINING` (`trust_calibrated = False`); requires a separately authorized experiment on the sealed `calib` split.
- **OOD Discrimination:** Overall `ood_auroc_uncertainty = 0.6667` (`peg_in_hole = 0.7559`, `compliant_prelift = 0.5747`, where `1 - trust_score` reaches `0.7026`); uncertainty-error correlation is strong (`pearson_r = 0.7725`, `spearman_rho = 0.6821`).

---

## 5. Training Objective & Parameter Utilization Audit

- **Effective Objective:** `L_distill = 0.0` (`distillation_active = False`, teacher representations absent). Only the 3-term objective (`1.0*L_sim + 0.5*L_mode + 0.25*L_sys_id`) was active.
- **Severe Objective Imbalance:**
  - `peg_in_hole`: `l_sim_dynamics = 6.0031` (`99.16%` of total loss), `0.5*l_mode_focal = 0.0352` (`0.58%`), `0.25*l_sys_id = 0.0159` (`0.26%`).
  - `compliant_prelift`: `l_sim_dynamics = -3.9648` (negative Gaussian NLL due to `pred_state_logvar` collapsing toward `-10` on smooth trajectories).
  - Saved `best.pt` AdamW `exp_avg_sq` activity: `kinematics_delta_head = 8.32e-04` vs `latent_friction_head = 1e-08` and `latent_mass_head = 1e-08` (~`83,000x` imbalance).

---

## 6. Checkpoint Preservation

- [hctt256_checkpoint_manifest.json](file:///C:/projects/horos-probe-1/Research-002/experiments/hctt256_first_training/diagnostics/hctt256_checkpoint_manifest.json) records SHA-256 checksums for `best.pt` and `last.pt` (`65,188,361` bytes each, excluded from Git). Durable object storage (S3/GCS with SHA-256 lock) is recommended.

---

## 7. Prioritized Next-Experiment Proposal (Experiment 2)

1. **Rebalance Multi-Task & Multi-Objective Loss Scales (Primary Bottleneck):** Normalize/rescale `l_sim_dynamics` per task (e.g., variance-normalized state MSE or logvar floor regularization) and increase `weight_sys_id` / `weight_mode_focal` so `sys_id` (`0.26%`) and `mode_focal` (`0.58%`) are not drowned out by `peg_in_hole` state MSE.
2. **Task-Conditional / Unbiased Sys-ID Evaluation & Active Probing:** Evaluate `mass` $R^2$ strictly within `compliant_prelift` (where mass actually varies) and leverage authorized `P1` active probing (P64) to excite friction/mass observability instead of passive `peg_in_hole` shortcuts.
3. **Class-Balanced Focal Weights for `Impact` & `FirstContact`:** Apply inverse-frequency class weights (`alpha_m`) in `compute_mode_focal_loss` to address `Impact` (`support=51`) and `FirstContact` boundary FNs.
4. **Epistemic Trust & OOD Signal:** Train `epistemic_trust_head` with explicit residual-ranking / OOD auxiliary calibration rather than leaving it weakly coupled to `latent_history_repr`.
5. **Authorized Conformal Calibration (Separate Milestone):** Run read-only split-conformal calibration on the `calib` split (`100` episodes) to set `conformal_quantiles` and `trust_calibrated = True`.
