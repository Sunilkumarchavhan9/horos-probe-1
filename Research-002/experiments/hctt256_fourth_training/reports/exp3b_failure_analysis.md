# HOROS PROBE-1 — Experiment 3B Failure & Error Distribution Analysis

**Target Checkpoints:** `exp3b_v1/best.pt` (Epoch 35) vs. `v1/best.pt` (Epoch 39) and `exp3a_v2/best.pt` (Epoch 1).

---

## 1. Prediction Error Distributions (Stage 3 Validation Split)

### A. `compliant_prelift` (`1,000` windows)

| Metric | Checkpoint | Mean | p50 | p90 | p95 | p99 | Max |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1` State MSE | `v1/best.pt` | **`0.004850`** | `0.000090` | **`0.000469`** | `0.027901` | **`0.079954`** | **`0.079954`** |
| `H1` State MSE | `exp3a_v2/best.pt` | `0.011829` | `0.000101` | `0.010114` | `0.135974` | `0.137056` | `0.137056` |
| `H1` State MSE | `exp3b_v1/best.pt` | `0.009518` | `0.000091` | `0.001901` | **`0.016346`** | `0.182395` | `0.182395` |
| `H1` Wrench MSE | `v1/best.pt` | `0.007847` | **`0.000733`** | `0.026856` | `0.045874` | `0.075522` | **`0.106876`** |
| `H1` Wrench MSE | `exp3a_v2/best.pt` | `0.018071` | `0.007353` | `0.045690` | `0.075730` | `0.132386` | `0.218260` |
| `H1` Wrench MSE | `exp3b_v1/best.pt` | **`0.006155`** | `0.001114` | **`0.014545`** | **`0.028001`** | **`0.052891`** | `0.231106` |

- **Observation:** In `compliant_prelift`, `exp3b_v1/best.pt` slashes `H1` wrench MSE across the bulk and upper quantiles (`p90: 0.014545 vs 0.026856` in `v1`, `p99: 0.052891 vs 0.075522` in `v1`). However, `H1` state MSE retains a `p99/max` tail at `0.182395` (vs `0.079954` in `v1`), which prevents `exp3b_v1/best.pt` from matching `v1`'s `compliant_prelift` state MSE.

### B. `peg_in_hole` (`1,500` windows)

| Metric | Checkpoint | Mean | p50 | p90 | p95 | p99 | Max |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1` State MSE | `v1/best.pt` | `5.390134` | **`0.000048`** | `0.080455` | `4.629772` | **`148.559347`** | `1042.014038` |
| `H1` State MSE | `exp3a_v2/best.pt` | `5.923617` | `0.000268` | `0.281907` | `5.117197` | `147.399304` | `1143.808105` |
| `H1` State MSE | `exp3b_v1/best.pt` | **`5.273188`** | `0.000228` | **`0.065407`** | **`2.546359`** | `207.289105` | **`916.651367`** |
| `H1` Wrench MSE | `v1/best.pt` | `0.088393` | **`0.000033`** | `0.054384` | `0.096905` | `2.561874` | `20.083876` |
| `H1` Wrench MSE | `exp3a_v2/best.pt` | `0.087870` | `0.000176` | `0.051021` | `0.105259` | `2.189677` | `17.322908` |
| `H1` Wrench MSE | `exp3b_v1/best.pt` | **`0.059993`** | `0.000061` | **`0.021564`** | **`0.052815`** | **`0.475310`** | **`16.918863`** |

- **Observation:** In `peg_in_hole`, `exp3b_v1/best.pt` improves `H1` wrench MSE at every upper quantile (`p99: 0.475310 vs 2.561874` in `v1`, a **5.4× reduction**) and lowers `H1` state `p95` (`2.546 vs 4.630`). However, extreme `p99` state-MSE outliers (`207.289 vs 148.559` in `v1`) and `H3`/`H20` drift remain.

---

## 2. Worst Failure Cases (`exp3b_v1/best.pt`)

1. **`compliant_prelift` `H1` State Outliers (`0.182395`):** Five distinct episodes (`0224edb4...`, `06bb886a...`, `169e4862...`, `2aa239e6...`, `2bc42a28...`) hit an identical `h1_state_mse = 0.182395` and `h1_wrench_mse = 0.000863` (likely a fixed initial/boundary window condition).
2. **`compliant_prelift` `H1` Wrench Outliers (`0.216–0.231`):** Five episodes (`71e22777...`, `3f8bbf0f...`, `be64d87f...`, `934f57fa...`, `3e39ea97...`) have `h1_wrench_mse = 0.2163–0.2311` alongside `h20_state_mse ~ 485.3` (unmasked terminal/post-horizon rollout windows).
3. **`peg_in_hole` Contact-Transition Spikes:** Episodes `f85a99a2...` (`h1_state_mse = 916.65`, `h1_wrench_mse = 12.84`) and `f2e17a9e...` (`h1_state_mse = 874.00`, `h1_wrench_mse = 8.30`) account for the heaviest `H1` state+wrench errors, alongside `f639f2d4...` (`h1_wrench_mse = 16.92`).
4. **`peg_in_hole` `Sliding` F1 Regression (`0.2851` vs `0.4954` in `v1`):** While `FirstContact` (`0.6977` vs `0.5887`) and `Impact` (`0.4972` vs `0.3056`) improved substantially over `v1`, `peg_in_hole` `Sliding` F1 (`support = 359` steps out of `21,500`) stayed depressed relative to `v1` (`0.2851` vs `0.4954`).
5. **`peg_in_hole` Constant-Mass Drift (`0.0613` RMSE vs `0.0040` in `v1`):** Even though `peg_in_hole` mass is fixed at `0.35 kg`, `latent_mass_head` drifted away from `0.35` (`RMSE 0.0613` vs `0.0040` in `v1`) because `l_sys_id_mass` is zero-masked on `peg_in_hole` while shared backbone representations shifted (`14.06%`).
