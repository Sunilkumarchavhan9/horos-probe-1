# HOROS PROBE-1 — Phase 1.4 Strict LOSO Evaluation Report

**Status:** **`CALIBRATION_COMPLETED_WITH_IDENTIFIABILITY_LIMITATIONS`**  
**Fairness Verification:** Both **Model C (`diagonal_calibrated`)** and **Model D (`coupled_articulation`)** were fitted strictly on the **2 training episodes** of each LOSO fold. Zero held-out leakage; zero surrogate mismatch (exact `cfg_mod`, friction, saturation, and joint limits matched).

---

## 1. Strict 4-Model Held-Out LOSO Comparison (`model_comparison.csv`)

| Fold (Held-Out) | Model | Pos RMSE (rad) | Vel RMSE (rad/s) | Cart XY RMSE (mm) | Min XY (mm) [true] | Final XY (mm) [true] | Sat `[J0, J2, J6]` [true] | J6 1s Drift [true] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Exp A** (`smoke26`) | `A_pd_lag` | `0.025493` | `0.069796` | `18.1409` | `6.922` [`9.532`] | `18.697` [`9.930`] | `[0, 0, 0]` [`261, 133, 261`] | `-0.032797` [`-0.026545`] |
| **Exp A** (`smoke26`) | `B_pd_lag_friction` | `0.026620` | `0.071106` | `18.2749` | `4.548` [`9.532`] | `17.671` [`9.930`] | `[0, 0, 0]` [`261, 133, 261`] | `-0.033143` [`-0.026545`] |
| **Exp A** (`smoke26`) | **`C_diagonal_calibrated`** | **`0.017860`** | `0.048260` | **`16.2784`** | `1.444` [`9.532`] | **`12.456`** [`9.930`] | `[0, 0, 0]` [`261, 133, 261`] | `-0.018933` [`-0.026545`] |
| **Exp A** (`smoke26`) | `D_coupled_articulation` | `0.018638` | **`0.046875`** | `18.1230` | `1.500` [`9.532`] | `13.201` [`9.930`] | `[0, 0, 0]` [`261, 133, 261`] | `-0.035243` [`-0.026545`] |
| **Exp B** (`smoke24`) | `A_pd_lag` | `0.026209` | `0.101115` | `13.3468` | `35.121` [`31.336`] | `35.121` [`31.336`] | `[29, 30, 38]` [`21, 23, 0`] | `-0.105035` [`-0.075703`] |
| **Exp B** (`smoke24`) | `B_pd_lag_friction` | `0.027178` | `0.101867` | `14.0875` | `34.938` [`31.336`] | `34.938` [`31.336`] | `[46, 30, 71]` [`21, 23, 0`] | `-0.101462` [`-0.075703`] |
| **Exp B** (`smoke24`) | **`C_diagonal_calibrated`** | **`0.018462`** | **`0.053822`** | `12.9853` | **`32.082`** [`31.336`] | **`32.082`** [`31.336`] | `[20, 68, 36]` [`21, 23, 0`] | `-0.086779` [`-0.075703`] |
| **Exp B** (`smoke24`) | `D_coupled_articulation` | `0.020890` | `0.062500` | **`12.8851`** | `38.464` [`31.336`] | `38.464` [`31.336`] | `[114, 103, 66]` [`21, 23, 0`] | **`-0.075557`** [`-0.075703`] |
| **Exp C** (`smoke22`) | `A_pd_lag` | `0.024073` | `0.079404` | `17.3092` | `4.853` [`0.559`] | `25.309` [`65.074`] | `[0, 20, 0]` [`225, 205, 139`] | `-0.014054` [`-0.051763`] |
| **Exp C** (`smoke22`) | `B_pd_lag_friction` | `0.025027` | `0.082646` | `18.6292` | `2.890` [`0.559`] | `22.543` [`65.074`] | `[20, 20, 0]` [`225, 205, 139`] | `-0.004870` [`-0.051763`] |
| **Exp C** (`smoke22`) | **`C_diagonal_calibrated`** | **`0.015311`** | **`0.065071`** | **`14.9029`** | **`0.496`** [`0.559`] | **`38.262`** [`65.074`] | `[0, 0, 0]` [`225, 205, 139`] | `+0.005421` [`-0.051763`] |
| **Exp C** (`smoke22`) | `D_coupled_articulation` | `0.032190` | `0.177886` | `24.0904` | `0.293` [`0.559`] | `0.961` [`65.074`] | `[117, 44, 186]` [`225, 205, 139`] | `-0.013120` [`-0.051763`] |

---

## 2. Scientific Verdict

- **Held-out joint position RMSE:** Model C (`diagonal_calibrated`) **outperforms** Model D (`coupled_articulation`) on **all 3 folds**.
- **Held-out Smoke-22 instability:** Model D degrades sharply (`pos RMSE 0.03219 vs 0.01531 rad`, `vel RMSE 0.17789 vs 0.06507 rad/s`, `final XY 0.961 vs 65.074 mm`).
- **Dataset limitation:** Only **3 episodes** exist (1 per Smoke run). These LOSO results are exploratory and do **not** establish broad generalization or validate a replica of live Isaac Lab physics.
