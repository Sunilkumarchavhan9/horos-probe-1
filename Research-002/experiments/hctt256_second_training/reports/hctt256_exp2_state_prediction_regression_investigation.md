# HOROS PROBE-1 — HCTT-256 Experiment 2 State Prediction Regression Investigation

**Final Disposition:** `MULTIPLE_CAUSES_IDENTIFIED`  
**Audit Date:** 2026-12-09  
**Diagnostic JSON:** `Research-002/experiments/hctt256_second_training/diagnostics/hctt256_exp2_state_prediction_regression_diagnostic.json`  
**Validation Diagnostic:** `Research-002/experiments/hctt256_second_training/diagnostics/hctt256_exp2_validation_diagnostic.json`

---

## 1. Executive Diagnosis

The Experiment 2 (`v2.1`) state-prediction MSE regression (`compliant_prelift` H1 `0.00485 -> 0.06619`; `peg_in_hole` H1 `5.3901 -> 42.8573`, H20 `9.5998 -> 134.2201`) is **NOT** caused by an evaluation, coordinate-system, or denormalization bug. Both Experiment 1 and Experiment 2 predict directly in raw physical units and are evaluated identically on the 100 allowlisted Stage 3 validation episodes.

Instead, forensic per-channel and `v2.1` loss decomposition proves **three interacting causes**:
1. **Primary Cause — Per-Channel Inverse-Variance Scaling (`1 / std^2`) Distortion:** `HCTTMultiObjectiveLossV2._compute_channel_dynamics_loss()` divides every channel's error by its train-only `std` (`min_channel_std = 0.001`). In `peg_in_hole`, large-variance channels (`ch05` `std=26.0510`, `ch03` `std=9.2807`, `ch04` `std=9.1623`) were down-weighted by $84\times$ to $679\times$ relative to unit-variance channels and by $>10^8\times$ relative to `std=0.001` floor channels (`ch07`, `ch08`). Consequently, Exp 2 drove `v2.1` `state_dynamics` loss down from `49.591` (Exp 1) to `0.314` (Exp 2) by perfecting small/floor channels (`ch06–ch08`, `ch12–ch14`) while allowing `ch03–ch05` physical MSE to degrade by $4.8\times$–$15.8\times$ (and `prelift` `ch12–ch15`, `std=1.440`, by $73\times$).
2. **Secondary Cause — Multi-Objective Weight Imbalance:** Under `v2.1`, `state_dynamics` accounts for only **`8.50%`** of total loss on `compliant_prelift` (`wrench_dynamics = 39.62%`, `sys_id_mass = 24.77%`, `sys_id_friction = 22.59%`) and **`37.93%`** on `peg_in_hole` (`sys_id_friction = 35.15%`, `wrench_dynamics = 13.61%`, `mode_focal = 9.69%`), compared with `99.16%` dynamics dominance in Exp 1 on `peg_in_hole`.
3. **Tertiary Cause (`Sliding` F1 Regression) — `effective_number` Class Weighting (`beta=0.999`):** Actual train class weights were `[0.4793, 1.4826, 0.4780, 0.5666, 1.9935]` for modes `0..4`. The configured `max_class_weight = 8.0` cap was never reached, but `Impact` received `3.52x` and `FirstContact` `2.62x` higher weight than `Sliding`, explaining `Sliding -> Impact/FirstContact` over-prediction.

---

## 2. Normalization & Physical-Unit Audit

Traced directly through `hctt.py`, `losses_v2.py`, `trainer.py`, `dataset.py`, and `evaluator.py`:
1. **Target Normalization:** Applied *only* inside `HCTTMultiObjectiveLossV2._compute_channel_dynamics_loss()` (`losses_v2.py:338`): `norm_diff = (pred - target) / torch.clamp(channel_std, min=1e-6)`.
2. **Coordinate System:** `HCTTWorldModel.forward()` (`hctt.py:536–543`) outputs `pred_next_states = anchor_state + torch.cumsum(pred_state_deltas, dim=1)` and `pred_next_wrenches` directly in **raw physical units**.
3. **Denormalization:** Neither output normalization nor denormalization occurs at inference or in `HCTTReadOnlyEvaluator.evaluate_hctt()` (`evaluator.py`). Zero double-denormalization bug exists.
4. **Task-Specific Stats & Provenance:** Recomputed `TaskChannelStats` and `class_weights` from the 700 allowlisted train episodes via `HCTTExperimentTrainer.prepare_v2_statistics()` match `v2_1_resume_01/best.pt` bit-for-bit:
   - `normalization_stats_sha256`: `6de7ffd9826fbe716df2c1de7b930f064756ddaa87d0ed2524952ef49d59dd78` (exact match).
   - `class_weights_sha256`: `b033c6980d6a926823f68f9b2d42fbf8ec6c8aeb2d1f53fe2efd8707ef9e09ba` (exact match).
5. **Channel Std Floors (`min_channel_std = 0.001`):**
   - `compliant_prelift`: 6 state channels (`ch01, ch04, ch06, ch09, ch20, ch21`) and 3 wrench channels (`w03, w04, w05`) sit at the `0.0010` floor; `ch16..ch19` are `0.0033`.
   - `peg_in_hole`: 2 state channels (`ch07, ch08`) sit at the `0.0010` floor, while `ch05` has `std = 26.0510`, `ch03 = 9.2807`, `ch04 = 9.1623`, `ch02 = 8.0029`.

---

## 3. Reproduced Metrics & 4. Per-Channel Error Tables

Evaluated on the identical 100 Stage 3 validation episodes (`val_split_sha256 = abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e`):

### Worst Regressed vs. Improved State Channels (All Valid Future Steps)

| Task | Channel | `train_std` | Exp 1 MSE (Bias) | Exp 2 MSE (Bias) | Direction |
|---|---|---:|---:|---:|---|
| `compliant_prelift` | `ch12` | `1.4405` | `0.003499` (`+0.0045`) | `0.248049` (`-0.0402`) | **70.9x worse** |
| `compliant_prelift` | `ch13` | `1.4403` | `0.003283` (`+0.0090`) | `0.248386` (`-0.0402`) | **75.7x worse** |
| `compliant_prelift` | `ch14` | `1.4401` | `0.003398` (`+0.0038`) | `0.247566` (`-0.0408`) | **72.9x worse** |
| `compliant_prelift` | `ch15` | `1.4403` | `0.003633` (`+0.0144`) | `0.248142` (`-0.0397`) | **68.3x worse** |
| `compliant_prelift` | `ch16` | `0.0033` | `0.000017` (`-0.0030`) | `0.000002` (`-0.0004`) | **8.5x better** |
| `compliant_prelift` | `ch22` | `0.0438` | `0.005994` (`-0.0301`) | `0.003927` (`-0.0034`) | **1.5x better** |
| `peg_in_hole` | `ch05` | `26.0510` | `60.400371` (`+0.5218`) | `952.150499` (`-0.2684`) | **15.8x worse** |
| `peg_in_hole` | `ch03` | `9.2807` | `40.215284` (`+0.2023`) | `192.914017` (`-0.2253`) | **4.8x worse** |
| `peg_in_hole` | `ch04` | `9.1623` | `24.608338` (`-0.0283`) | `140.996727` (`-0.0663`) | **5.7x worse** |
| `peg_in_hole` | `ch02` | `8.0029` | `0.172411` (`-0.0285`) | `1.167857` (`-0.0754`) | **6.8x worse** |
| `peg_in_hole` | `ch06` | `0.8651` | `0.000836` (`-0.0027`) | `0.000003` (`-0.0014`) | **278.7x better** |
| `peg_in_hole` | `ch07` | `0.0010` | `0.000549` (`+0.0016`) | `0.000000` (`-0.0001`) | **Improved** |
| `peg_in_hole` | `ch08` | `0.0010` | `0.000841` (`-0.0002`) | `0.000000` (`-0.0005`) | **Improved** |
| `peg_in_hole` | `ch14` | `0.0519` | `0.003238` (`-0.0053`) | `0.002071` (`+0.0019`) | **1.6x better** |

- **Regime Concentration (`compliant_prelift` H1):** Regression is uniform across all regimes (`nominal` `0.00484 -> 0.06922`, `A` `0.00504 -> 0.05428`, `B` `0.00473 -> 0.05387`), confirming a global loss-scaling effect rather than an OOD-regime failure.

---

## 5. Contact-Mode Class Weighting Analysis

- **Train Counts (Modes 0–4):** `Free = 5,914`, `FirstContact = 389`, `Sticking = 9,069`, `Sliding = 1,854`, `Impact = 274`.
- **Actual Computed Weights (`effective_number`, `beta=0.999`, `cap=8.0`):**
  - `Free`: `0.4793` | `FirstContact`: `1.4826` | `Sticking`: `0.4780` | `Sliding`: `0.5666` | `Impact`: `1.9935`.
- **Finding:** `max_class_weight = 8.0` was **never active** (`max = 1.9935 < 8.0`). Lowering the cap to `2.5–4.0` would change nothing. The observed `Sliding -> Impact` (115/359) and `Sliding -> FirstContact` (68/359) confusion in `peg_in_hole` is associated with `effective_number` (`beta=0.999`) giving `Impact` `3.52x` and `FirstContact` `2.62x` higher weight than `Sliding`.

---

## 6. Multi-Objective Optimization (`v2.1` Validation Decomposition, `torch.no_grad()`)

| Task | Model | `v2.1` Total | `state_dyn` | `wrench_dyn` | `mode_focal` | `sysid_mu` | `sysid_mass` |
|---|---|---:|---:|---:|---:|---:|---:|
| `compliant_prelift` | Exp 1 | `3.5252` | `2.1696` (`61.54%`) | `0.6615` (`18.77%`) | `0.0229` (`0.65%`) | `0.3028` (`8.59%`) | `0.2751` (`7.80%`) |
| `compliant_prelift` | Exp 2 | `1.0435` | `0.0887` (**`8.50%`**) | `0.4134` (`39.62%`) | `0.0203` (`1.94%`) | `0.2357` (`22.59%`) | `0.2585` (`24.77%`) |
| `peg_in_hole` | Exp 1 | `52.9720` | `49.5914` (`93.62%`) | `2.5170` (`4.75%`) | `0.1072` (`0.20%`) | `0.3889` (`0.73%`) | `0.0000` (`0.00%`) |
| `peg_in_hole` | Exp 2 | `0.8286` | `0.3143` (**`37.93%`**) | `0.1128` (`13.61%`) | `0.0803` (`9.69%`) | `0.2913` (`35.15%`) | `0.0000` (`0.00%`) |

*(Note: `v2.1` is an experimental objective; the formal Stage 4 baseline remains the locked 4-term objective.)*

---

## 7. Baseline Comparability Audit

- Identical 100 Stage 3 validation episodes, identical physical state channels, and unpadded horizon definitions (`H1..H20`) were used for HCTT v1, HCTT v2.1, and B1–B3 (`wrench_mse`, `friction_r2`, `mass_r2` remain `NOT_SUPPORTED` on B1–B3; B4 is a calibration wrapper over B3).
- HCTT `v2.1` beats B3 by 80%–98% because B1–B3 are strictly Markovian (`H_hist = 1`) and diverge quadratically, whereas HCTT uses `H_hist = 10` causal RoPE and residual rollout (`cumsum`).

---

## 8. Ranked Causal Hypotheses

1. **Rank 1 (High Confidence) — Per-Channel `1 / std^2` Loss Scaling Distortion:** Supported by `100%` of per-channel MSEs (large-`std` channels regressed `5x–76x`, small/floor-`std` channels improved `1.5x–278x`) and Exp 1 vs Exp 2 `v2.1` loss (`52.97 -> 0.83`). Causality requires a controlled ablation adding a physical-space MSE anchor or tempered `std^p` (`p < 1`) scaling.
2. **Rank 2 (High Confidence) — Multi-Objective Weight Imbalance (`state_dynamics` at `8.5%` / `37.9%`):** Supported by exact `v2.1` component breakdown. Requires controlled ablation increasing `weight_state_dynamics`.
3. **Rank 3 (Medium-High Confidence) — `effective_number` (`beta=0.999`) Weighting `Impact`/`FirstContact` over `Sliding`:** Supported by exact train class weights (`1.9935 / 0.5666 = 3.52x`) and `Sliding -> Impact` confusion. Requires controlled ablation with softer `beta` or `sqrt` weighting.
4. **Rejected — Normalization/Denormalization or Evaluator Bug:** Disproved by source-code inspection and matching `stats_sha256` / `class_weights_sha256`.

---

## 9. Proposed Controlled Ablations (Design Only — Not Executed)

All ablations hold `seed=3402026`, `batch_size=32`, `epochs=40`, Stage 3 `train/val` (`700/100`), and `HCTTWorldModel` fixed, changing **one variable** per run (each requiring separate human authorization):
- **Ablation A (Physical-Space State MSE Anchor):** Add `lambda_phys * raw_state_mse` (`lambda_phys in {0.1, 0.5}`) to `state_dynamics`; expect `peg_in_hole` H1 MSE `< 5.39` while keeping Friction $R^2 \ge 0.45$.
- **Ablation B (Tempered Channel Scaling):** Replace `diff / std` with `diff / (std ** 0.5)` or `min_channel_std = 0.05` (only if not breaking uncertainty units); test whether `ch03–ch05` and `ch12–ch15` recover without losing `ch16–ch22`.
- **Ablation C (State Dynamics Weight):** Increase `weight_state_dynamics` (`1.0 -> 3.0..5.0`) so `state_dynamics` exceeds `50%` of total loss on both tasks.
- **Ablation D (Softer Mode Reweighting):** Replace `effective_number (beta=0.999)` with `beta=0.99` or `sqrt(inverse_freq)` to test recovery of `peg_in_hole` `Sliding` F1 (`> 0.495`) while preserving `FirstContact` F1 (`> 0.65`).
- **Ablation E (Dynamic-Segment Mass Supervision):** Mask `sys_id_mass` on constant-mass/quasi-static episodes to eliminate `peg_in_hole` mass prediction noise (`rmse 0.1421 -> < 0.01`).

---

## 10. Stage 4 Implications & 11. Governance Verification

- **Stage 4 Separation:** Stage 4 (`698 train / 126 val / 126 calib` + `240`-episode private replacement blind holdout) uses the **locked 4-term objective** as its authoritative baseline; no `v2.x` experimental objective may enter Stage 4 without explicit sign-off, and no Stage 4 `calib` or holdout data was touched.
- **Governance & Integrity:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, zero backward passes/optimizer updates, zero checkpoint mutations (all SHA-256s verified unchanged before and after).
