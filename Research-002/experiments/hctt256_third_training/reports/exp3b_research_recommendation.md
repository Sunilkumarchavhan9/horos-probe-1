# HOROS PROBE-1 — HCTT-256 Experiment 3B Research Recommendation

**Status:** Proposal / Diagnostic Recommendation Only (No Config Modified, No Authorization Created, No Training Executed)  
**Basis:** `Research-002/experiments/hctt256_third_training/reports/exp3a_post_training_forensic_audit.md`

---

## 1. Core Diagnosis Driving Experiment 3B

Experiment 3A proved that `bounded_relative_group_std` (`active_std_eps = 0.0`) **solves** Experiment 2's state-prediction blowup (`peg_in_hole` H20 state MSE `134.22 -> 9.31`). However, Experiment 3A failed to train beyond Epoch 1 because:

1. Epoch 1 actually executed at **`lr = 3.0e-5`** (prior to `scheduler.step()`), producing the best validation loss (`0.949670`) with clean `~2.8%` backbone delta.
2. Epochs 2–4 ramped LR 4×–10× to **`3.0e-4`** with zeroed AdamW moments (`exp_avg`, `exp_avg_sq`), spiking `train_loss` (`1.387 -> 2.245`), `val_loss` (`0.950 -> 1.768`), and drifting the Transformer backbone by `~29%–30%` L2 by Epoch 9.

---

## 2. Recommended Design for Experiment 3B

Preserve the frozen Experiment 3A architecture, dataset split (`700/100`), seed (`3402026`), `bounded_relative_group_std` (`active_std_eps = 0.0`), and `v1/best.pt` initialization, and change **only the fine-tuning optimization schedule**:

1. **Lower Peak Learning Rate (`3e-5` or `5e-5` instead of `3e-4`):**
   - Keep the fine-tuning peak LR in the `3e-5`–`5e-5` range where Epoch 1 demonstrably improved `v1/best.pt` without destabilizing `compliant_prelift` wrench/state dynamics or drifting the Transformer backbone.
   - Set `min_learning_rate = 3e-6` (or `5e-6`).
2. **Longer Warmup (`5–6` epochs from `0.1 × lr_peak`):**
   - Allow AdamW's zeroed `exp_avg` / `exp_avg_sq` moments and the `kinematics_logvar_head` / `wrench_logvar_head` re-centering to stabilize before reaching peak LR.
3. **Differential Learning Rates (Optional Ablation / Secondary Lever):**
   - Apply `0.25×`–`0.5×` LR multiplier to the pretrained Transformer backbone (`layers.0..5` + input projections) while keeping `1.0×` LR on the prediction/sys-id/uncertainty heads (`contact_mode_head`, `latent_friction_head`, `kinematics_logvar_head`, `wrench_logvar_head`, `epistemic_trust_head`), preventing the `~30%` backbone drift observed in Exp 3A while allowing `Sliding F1` and `Friction R^2` to improve.
4. **Fix LR History Logging Clarity (Non-Functional Audit Improvement):**
   - Record the **actual LR used during the epoch** (before `scheduler.step()`), alongside post-step LR, so future training reports cannot misattribute Epoch `k+1`'s LR to Epoch `k`.

---

## 3. Acceptance Criteria for Experiment 3B

Before proceeding to held-out conformal calibration, Experiment 3B should:
1. Converge past Epoch 1 (e.g., best epoch >= 10) without `train_loss` spikes during warmup.
2. Beat `v1/best.pt` on **both** physical state/wrench MSE (`compliant_prelift` and `peg_in_hole`) **and** Contact-Mode Macro-F1 (`> 0.8331`), Friction $R^2$ (`> 0.4902`), and OOD AUROC (`> 0.89`).
3. Keep `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, and protected splits untouched until explicit human authorization.
