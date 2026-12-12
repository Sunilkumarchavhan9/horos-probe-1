# HOROS PROBE-1 — Experiment 3B Final Disposition

**Experiment ID:** `hctt256_stage3_exp3b_conservative_lr_v1`  
**Final Classification:** **`IMPROVED_OVER_EXP3A_BUT_REGRESSIONS_REMAIN`**

---

## 1. Evidence Supporting the Classification

### A. Confirmed Over Experiment 3A (`exp3a_v2/best.pt` and `exp3a_v2/last.pt`)
1. **Training Stability & Backbone Preservation:** Replacing `3e-4` peak LR (3-epoch warmup) with `3e-5 -> 5e-5 -> 5e-6` (5-epoch warmup, 35-epoch cosine decay) eliminated Epoch 2–4 divergence, advanced the best checkpoint from Epoch 1 (`val_loss = 0.949670`) to **Epoch 35** (`val_loss = 0.639589`), and cut Transformer backbone drift in half (`14.06%` over 35 epochs vs. `28.82%` over 9 epochs in Exp 3A).
2. **Physical Wrench & State Improvements over Exp 3A:**
   - `compliant_prelift` `H1` wrench MSE improved **65.9%** (`0.006155` vs `0.018071`) and `H1..H20` state MSE improved at every horizon (`H3: 0.000828 vs 0.005279`).
   - `peg_in_hole` `H1` wrench MSE improved **31.7%** (`0.059993` vs `0.087870`); `H1..H10` state MSE improved at every horizon (`H1: 5.273 vs 5.924`, `H10: 7.967 vs 10.745`).
3. **Contact & System-ID Gains Over Both Exp 3A and `v1/best.pt`:**
   - `peg_in_hole` Macro-F1 reached **`0.6867`** (vs `0.6149` Exp 3A, `0.6649` `v1`), driven by `FirstContact` (`0.6977`) and `Impact` (`0.4972`).
   - `compliant_prelift` Friction $R^2$ reached **`0.5604`** (vs `0.4528` Exp 3A, `0.4797` `v1`); `peg_in_hole` Friction $R^2$ reached **`0.1874`** (vs `0.0521` Exp 3A, `0.0893` `v1`).
   - `compliant_prelift` `H1` wrench MSE (`0.006155`) and `peg_in_hole` `H1` wrench MSE (`0.059993`) both beat `v1/best.pt` (`0.007847` and `0.088393`).

### B. Remaining Regressions vs. Experiment 1 (`v1/best.pt`)
1. **`compliant_prelift` State Prediction MSE:** Still worse than `v1/best.pt` at every horizon (`H1: 0.009518 vs 0.004850`, `H3: 0.000828 vs 0.000505`, `H5: 0.001268 vs 0.000948`, `H10: 0.002036 vs 0.001635`, `H20: 0.008655 vs 0.005382`).
2. **`peg_in_hole` `Sliding` F1:** `0.2851` vs `0.4954` in `v1/best.pt` (`-0.2103`).
3. **`peg_in_hole` State MSE at `H3, H5, H20`:** `H3` (`6.231 vs 5.627`), `H5` (`6.682 vs 6.653`), and `H20` (`10.286 vs 9.600`) remain worse than `v1/best.pt`.
4. **`peg_in_hole` Constant-Mass RMSE:** Drifted from `0.0040` (`v1`) to `0.0613` (`exp3b_best`).
5. **Calibration:** `trust_calibrated = false`, `conformal_coverage = UNCALIBRATED_PRETRAINING`.

---

## 2. Recommendation

Do **not** promote `exp3b_v1/best.pt` as a full replacement for `v1/best.pt` without addressing the remaining `compliant_prelift` state MSE and `peg_in_hole` `Sliding` F1 / `H20` state MSE regressions. Stop here as instructed; do not initiate Experiment 3C or any new training without separate human authorization.
