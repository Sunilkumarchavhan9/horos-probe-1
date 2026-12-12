# HOROS PROBE-1 — Experiment 3B Targeted Physical Error Analysis

**Scope:** Read-only analysis on the frozen Stage 3 validation split (`100` episodes, `2,500` windows) comparing `v1/best.pt`, `exp3a_v2/best.pt`, and `exp3b_v1/best.pt`. Calibration/test/holdout splits were not accessed.

---

## 1. Peg-in-Hole `Sliding` Prediction Errors (`359` ground-truth `Sliding` steps)

| Checkpoint | Predicted `Free` | Predicted `FirstContact` | Predicted `Sticking` | Predicted `Sliding` (Correct) | Predicted `Impact` | `Sliding` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1/best.pt` | `89` | `18` | `107` | **`135`** | `10` | **`0.4954`** |
| `exp3a_v2/best.pt` | `63` | `45` | `101` | `42` | **`108`** | `0.1976` |
| `exp3b_v1/best.pt` | `45` | `63` | `101` | `67` | **`83`** | `0.2851` |

- **Root Cause:** Under v2.1 `effective_number` class weighting (`Impact` weight `1.993` vs. `Sliding` weight `0.567`) + focal loss, rare `Impact` and `FirstContact` predictions spill onto `Sliding` steps (`83` predicted `Impact`, `63` predicted `FirstContact` in Exp 3B vs. `10` and `18` in `v1`). Action norms on correctly classified vs. misclassified `Sliding` steps are nearly identical (`0.9534` vs `0.9605`), confirming this is a **decision-boundary/class-weighting shift**, not an action-magnitude failure.

---

## 2. Peg-in-Hole Mass Estimation Error (Constant `0.35 kg` Target)

| Checkpoint | Mean Pred Mass (kg) | Std (kg) | Range `[min, max]` | `corr(pred_mass, pred_mu)` | RMSE (kg) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1/best.pt` | `0.3487` | **`0.0038`** | `[0.3104, 0.3709]` | `0.1528` | **`0.0040`** |
| `exp3a_v2/best.pt` | `0.3665` | `0.0183` | `[0.2999, 0.3939]` | `0.6161` | `0.0247` |
| `exp3b_v1/best.pt` | `0.3439` | `0.0610` | `[0.2411, 0.7291]` | `0.4502` | `0.0613` |

- **Root Cause:** `peg_in_hole` has zero variance in mass (`0.35 kg`), so `sys_id_variance_gate = true` zeroes `l_sys_id_mass` on `peg_in_hole`. Because `latent_mass_head` received zero `peg_in_hole` gradient while the shared Transformer backbone shifted `14.06%`, `pred_mass_kg` coupled to the shared friction/history representation (`r = 0.4502`).

---

## 3. Compliant-Prelift State Prediction Regressions (`23` channels)

The `compliant_prelift` `H1` state MSE increase (`0.004850 -> 0.009518`) is concentrated in:
1. **Channels `ch[12..15]`:** `0.0262–0.0278` (`v1`) -> `0.0525–0.0545` (`exp3b_best`, **~1.96×** at `H1`; **3.7×–9.2×** at `H20`).
2. **Channels `ch[0, 3, 7, 10]`:** `0.000066–0.000227` (`v1`) -> `0.000827–0.000895` (`exp3b_best`, **3.6×–13.2×** at `H1`).
3. **By Mode (`H1`):** `Free` (`n=50`) regressed from `0.079954` (`v1`) to `0.182395` (`exp3b_best`, **2.28×**), while `Impact` (`n=35`) **improved 3.8×** (`0.020187 -> 0.005343`).

---

## 4. Long-Horizon Prediction Drift (`H1 -> H20`)

- In `peg_in_hole`, `H20` state MSE (`9.600` -> `10.286`) is dominated by kinematic velocity/position channels `ch[05]` (`139.48 -> 146.95`), `ch[03]` (`2.16 -> 3.91`), and `ch[04]` (`1.24 -> 2.43`), whereas `ch[06..14]` (orientation and 6-axis wrench channels) **improved 1.1×–16×** at `H20`.

---

## 5. Correlation with Contact Transitions & Action Conditions

| Condition (`exp3b_best`) | `compliant_prelift` `H1` State MSE | `compliant_prelift` `H1` Wrench MSE | `peg_in_hole` `H1` State MSE | `peg_in_hole` `H1` Wrench MSE |
| :--- | :---: | :---: | :---: | :---: |
| **Contact Transition (`mode(t) != mode(t+1)`)** | **`0.088689`** (`n=105`) | `0.003570` | **`23.0725`** (`n=152`) | **`0.4838`** |
| **Steady Contact (`mode(t) == mode(t+1)`)** | `0.000230` (`n=895`) | `0.006459` | `3.2661` (`n=1,348`) | `0.0122` |
| **Transition / Steady Ratio** | **385×** | 0.55× | **7.1×** | **39.6×** |
| **Low Action (`<= Q25`)** | `0.000167` | `0.007942` | `0.0470` | `0.0017` |
| **High Action (`>= Q75`)** | **`0.025440`** (**152×**) | `0.003113` | **`10.4993`** (**223×**) | **`0.1183`** (**69×**) |

Contact transitions and high-action regimes account for virtually all large `H1` physical prediction spikes, motivating 3D contact-geometry and force-grounded world modeling in the next research phase.
