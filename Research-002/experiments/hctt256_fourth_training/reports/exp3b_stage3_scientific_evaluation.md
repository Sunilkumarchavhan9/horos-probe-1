# HOROS PROBE-1 — HCTT-256 Experiment 3B Stage 3 Scientific Evaluation

**Experiment ID:** `hctt256_stage3_exp3b_conservative_lr_v1`  
**Decision:** `IMPROVED_OVER_EXP3A_BUT_REGRESSIONS_REMAIN`  
**Protocol:** Read-only Stage 3 validation (`100` episodes, `2,500` windows; `val_split_sha256 = abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e`). Calibration, test, private holdout, and blind evaluation splits were **not** accessed.

---

## 1. Checkpoint Integrity & Provenance

All 5 checkpoints were verified by SHA-256 before and after read-only evaluation (`sha256_invariant = true`):

| Checkpoint | Epoch | Global Step | Internal `val_loss` | SHA-256 |
| :--- | :---: | :---: | :---: | :--- |
| `v1/best.pt` (Exp 1) | 39 | 21,372 | `2.012283` *(v1 obj)* | `66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221` |
| `exp3a_v2/best.pt` (Exp 3A Best) | 1 | 658 | `0.949670` *(v2.1 obj)* | `59f3b5a644dd385179d1dec4b7c00b29d3cc062e1cd0a0a263a75040a7c9d278` |
| `exp3a_v2/last.pt` (Exp 3A Last) | 9 | 5,922 | `1.289645` *(v2.1 obj)* | `a155d61810271db4c82202f203714e9d0fa6f4c060ac7a9e877de6d5aac240fb` |
| `exp3b_v1/best.pt` (Exp 3B Best) | 35 | 23,030 | `0.639589` *(v2.1 obj)* | `7167d72c015abd30e7f4d4d107e9c6e9a06bb583cca0fb5d3444f9063f6be4bf` |
| `exp3b_v1/last.pt` (Exp 3B Last) | 40 | 26,320 | `0.667914` *(v2.1 obj)* | `168c4646ccea44db88d0ad505b866ec2f01e38c543f5d872d251f454166119ba` |

*(Note: Internal training/validation losses use different objectives between Exp 1 and Exp 3A/3B and are not treated as independent physical prediction validation.)*

---

## 2. Task-Stratified Stage 3 Physical & Scientific Metrics

### A. `compliant_prelift` (`1,000` windows)

| Metric | `v1/best.pt` | `exp3a_v2/best.pt` | `exp3a_v2/last.pt` | `exp3b_v1/best.pt` | `exp3b_v1/last.pt` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| State MSE `H=1` | **`0.004850`** | `0.011829` | `0.021988` | `0.009518` | `0.009352` |
| State MSE `H=3` | **`0.000505`** | `0.005279` | `0.008104` | `0.000828` | `0.000776` |
| State MSE `H=5` | **`0.000948`** | `0.006089` | `0.009250` | `0.001268` | `0.001209` |
| State MSE `H=10` | **`0.001635`** | `0.008502` | `0.012462` | `0.002036` | `0.001959` |
| State MSE `H=20` | **`0.005382`** | `0.010289` | `0.043361` | `0.008655` | `0.007621` |
| Wrench MSE `H=1` | `0.007847` | `0.018071` | `0.069288` | `0.006155` | **`0.006004`** |
| Wrench MSE `H=3..20` | `0.0151 / 0.0240 / 0.0400 / 0.0902` | `0.0288 / 0.0374 / 0.0519 / 0.1424` | `0.0650 / 0.0817 / 0.1072 / 0.2129` | `0.0164 / 0.0265 / 0.0410 / 0.0957` | `0.0161 / 0.0263 / 0.0408 / 0.0945` |
| Contact Macro-F1 (present) | `0.9682` | `0.9491` | `0.9656` | **`0.9695`** | `0.9694` |
| Sliding F1 / Impact F1 | `0.9151` / `1.0000` | `0.9169` / `0.9231` | `0.9077` / `1.0000` | **`0.9198` / `1.0000`** | **`0.9198` / `1.0000`** |
| Friction $R^2$ / RMSE | `0.4797` / `0.1261` | `0.4528` / `0.1293` | `0.4459` / `0.1301` | **`0.5604` / `0.1159`** | `0.5594` / `0.1160` |
| Mass $R^2$ / RMSE | `0.4447` / `0.1327` | `0.4382` / `0.1335` | `0.3789` / `0.1403` | **`0.4513` / `0.1319`** | `0.4471` / `0.1324` |
| OOD AUROC (total unc) | `0.5747` | **`0.6231`** | `0.4287` | `0.6176` | `0.6164` |
| State Unc-Err Corr (Pearson / Spearman) | `0.9816 / 0.6410` | `0.9630 / 0.6272` | `0.9473 / 0.2849` | `0.9596 / 0.6333` | `0.9587 / 0.6356` |
| Wrench Unc-Err Corr (Pearson / Spearman) | `0.7685 / 0.8040` | `0.5811 / 0.5750` | `0.7371 / 0.7023` | `0.5567 / 0.5779` | `0.5678 / 0.5947` |
| Mode ECE / Brier | **`0.0808 / 0.0808`** | `0.1224 / 0.1039` | `0.1184 / 0.0993` | `0.0853 / 0.0811` | `0.0846 / 0.0807` |

*(Note: `FirstContact` has `0` support in the `compliant_prelift` validation split, so `macro_f1_all_5 = 0.7756` for Exp 3B best vs `0.7745` for `v1` and `0.7593` for Exp 3A best.)*

### B. `peg_in_hole` (`1,500` windows)

| Metric | `v1/best.pt` | `exp3a_v2/best.pt` | `exp3a_v2/last.pt` | `exp3b_v1/best.pt` | `exp3b_v1/last.pt` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| State MSE `H=1` | `5.390134` | `5.923617` | `22.468046` | **`5.273188`** | `5.555898` |
| State MSE `H=3` | **`5.626930`** | `7.024180` | `24.636035` | `6.231481` | `6.433782` |
| State MSE `H=5` | **`6.653066`** | `8.400022` | `21.964432` | `6.682310` | `7.164144` |
| State MSE `H=10` | `8.396569` | `10.745313` | `21.932314` | **`7.966845`** | `8.984616` |
| State MSE `H=20` | `9.599768` | **`9.308799`** | `10.736042` | `10.285733` | `10.219190` |
| Wrench MSE `H=1` | `0.088393` | `0.087870` | `0.124671` | **`0.059993`** | `0.067462` |
| Wrench MSE `H=3..20` | `0.0764 / 0.0908 / 0.1176 / 0.0616` | `0.1131 / 0.1423 / 0.1648 / 0.0619` | `0.1527 / 0.1208 / 0.1412 / 0.0599` | `0.0873 / 0.0924 / 0.0937 / 0.0582` | `0.0931 / 0.1084 / 0.1201 / 0.0574` |
| Contact Macro-F1 | `0.6649` | `0.6149` | `0.6300` | **`0.6867`** | `0.6593` |
| `FirstContact` F1 | `0.5887` | `0.6372` | `0.6584` | `0.6977` | **`0.7039`** |
| `Sliding` F1 | **`0.4954`** | `0.1976` | `0.2815` | `0.2851` | `0.2834` |
| `Impact` F1 | `0.3056` | `0.2990` | `0.2667` | **`0.4972`** | `0.3558` |
| Friction $R^2$ / RMSE | `0.0893` / `0.1223` | `0.0521` / `0.1248` | `0.1848` / `0.1157` | `0.1874` / `0.1155` | **`0.1966` / `0.1149`** |
| Mass RMSE *(const 0.35 kg, $R^2$ N/A)* | **`0.0040`** | `0.0247` | `0.0475` | `0.0613` | `0.0660` |
| OOD AUROC (total unc) | `0.7559` | **`0.8918`** | `0.7809` | `0.8565` | `0.8554` |
| State Unc-Err Corr (Pearson / Spearman) | `0.7355 / 0.8342` | `0.6604 / 0.8471` | `0.6981 / 0.5281` | `0.7503 / 0.5222` | `0.7601 / 0.4889` |
| Wrench Unc-Err Corr (Pearson / Spearman) | `0.8180 / 0.9269` | `0.8013 / 0.7180` | `0.8569 / 0.8170` | `0.8417 / 0.8233` | `0.8601 / 0.7921` |
| Mode ECE / Brier | `0.1162 / 0.1007` | `0.1499 / 0.1240` | `0.0864 / 0.0948` | `0.0751 / **`0.0793`** | **`0.0717`** / `0.0796` |

### C. Uncalibrated Outputs Disclosure
- `trust_calibrated = false` and `conformal_coverage = "UNCALIBRATED_PRETRAINING"` across all 5 checkpoints. `epistemic_trust_head` and `conformal_quantiles` remain uncalibrated because the Stage 3 calibration split was intentionally not accessed.

---

## 3. Per-Task Exp 3A/3B v2.1 Objective Loss Decomposition (`torch.no_grad()`)

| Component | Prelift `v1` | Prelift `3A Best` | Prelift `3B Best` | PIH `v1` | PIH `3A Best` | PIH `3B Best` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `loss_total` | `2.810202` | `1.142556` | **`0.908782`** | `5.768781` | `0.818343` | **`0.456309`** |
| `l_state_dynamics` | `2.957348` | `0.063129` | **`-0.161618`** | `5.429914` | `0.352758` | **`-0.026675`** |
| `l_wrench_dynamics` | `1.323030` | `0.929077` | **`0.835638`** | `5.034071` | `0.250536` | **`0.102292`** |
| `l_mode_focal` | `0.022906` | `0.026728` | **`0.022273`** | `0.107237` | `0.093495` | **`0.072551`** |
| `l_sys_id_friction` | `0.605644` | `0.611999` | **`0.513071`** | `0.777810` | `0.779760` | **`0.638288`** |
| `l_sys_id_mass` | `0.550204` | `0.552934` | **`0.523538`** | `0.000000` | `0.000000` | `0.000000` |

*(Negative `l_state_dynamics` values occur because the v2.1 loss combines MSE with Gaussian log-variance NLL `0.5 * logvar`, which becomes negative when predicted log-variance is negative.)*

---

## 4. Parameter & Backbone Drift vs. `v1/best.pt`

| Checkpoint | Epoch | Global Step | Total Rel Drift *(excl. conformal NaN)* | Backbone Rel Drift (`layers`+`final_norm`) | Backbone L2 Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exp3a_v2/best.pt` | 1 | 658 | `0.022895` | `0.027988` | `2.778068` |
| `exp3a_v2/last.pt` | 9 | 5,922 | `0.228056` | `0.288217` | `28.608566` |
| `exp3b_v1/best.pt` | 35 | 23,030 | `0.118357` | `0.140608` | `13.956843` |
| `exp3b_v1/last.pt` | 40 | 26,320 | `0.120088` | `0.142669` | `14.161403` |

Lower LR (`3e-5 -> 5e-5 -> 5e-6`) cut Transformer backbone drift by **more than half** (`14.06%` over 35 epochs vs. `28.82%` over 9 epochs in Exp 3A) and produced tight convergence between `exp3b_v1/best.pt` (Ep 35) and `exp3b_v1/last.pt` (Ep 40).
