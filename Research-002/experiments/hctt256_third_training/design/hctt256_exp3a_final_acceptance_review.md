# HOROS PROBE-1 — HCTT-256 Experiment 3A Final Pre-Training Acceptance Review

**Final Disposition:** `APPROVED_FOR_HUMAN_TRAINING_AUTHORIZATION`  
**Review Date:** 2026-12-10  
**Frozen Config Proposal:** `Research-002/experiments/hctt256_third_training/design/hctt256_exp3a_training_config_frozen.json`  
**Governance:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0` (Design-Only Review; No Training Authorized)

---

## 1. Mathematical Unit-Invariance Verification

For each physical-unit group $G$ with active standard deviations $\{\sigma_j > 10^{-9} : j \in G\}$, Experiment 3A defines:
$$\sigma_{\text{ref}}(G) = \operatorname{median}\{\sigma_j : j \in G, \sigma_j > 10^{-9}\}, \qquad s_i = \sigma_{\text{ref}}(G) \cdot \operatorname{clip}\!\left(\frac{\sigma_i}{\sigma_{\text{ref}}(G)},\; 0.25,\; 4.0\right)$$
Under any positive unit conversion $\alpha > 0$ applied to group $G$ ($\sigma_i' = \alpha \sigma_i$, $\hat{y}_i' = \alpha \hat{y}_i$, $y_i' = \alpha y_i$), $\sigma_{\text{ref}}'(G) = \alpha \sigma_{\text{ref}}(G)$, so $s_i' = \alpha s_i$, and the normalized residual $(\hat{y}_i' - y_i') / s_i' = (\hat{y}_i - y_i) / s_i$ is **identically invariant**.

**Synthetic Arithmetic Verification (Zero Model Training):**
- `mm -> m` ($\alpha = 10^{-3}$): `max_abs_diff = 8.882e-16`
- `mm/s -> m/s` ($\alpha = 10^{-3}$): `max_abs_diff = 4.441e-16`
- `deg -> rad` ($\alpha = \pi / 180$): `max_abs_diff = 3.553e-15`
- `N·m -> N·mm` ($\alpha = 10^3$): `max_abs_diff = 1.776e-15`

---

## 2. Duplicated Wrench Target Analysis (`peg_in_hole` State `[9:15]`)

- **Confirmed Duplication:** In `Research-002/src/selection_aware/counterfactual_rollout.py:104–108`, `peg_in_hole` `states[:, 9:15]` (`[Fx, Fy, Fz, Tx, Ty, Tz]`) are identical to `wrenches[:, 0:6]`.
- **Combined Effective Coefficient Calculation (`losses_v2.py:334, 346, 559–560`):**
  - `state_dynamics` averages over `denom_steps * 15` and is weighted by `weight_state_dynamics = 0.5` (`mse_weight = 1.0`): state-path MSE coefficient on $(\hat{w}_j - w_j)^2$ is $\frac{0.5}{15 \cdot s_{\text{state}, 9+j}^2} = \frac{1}{30 \cdot s_{\text{state}, 9+j}^2}$.
  - `wrench_dynamics` averages over `denom_steps * 6` and is weighted by `weight_wrench_dynamics = 0.5`: wrench-path MSE coefficient is $\frac{0.5}{6 \cdot s_{\text{wrench}, j}^2} = \frac{1}{12 \cdot s_{\text{wrench}, j}^2}$.
  - Because all 6 wrench channels have `relative_std` in `[0.522, 1.446]` (strictly inside `[0.25, 4.0]`), `s_state[9+j] == s_wrench[j] == sigma_j` in **both** Experiment 2 and Experiment 3A:
    $$\text{Combined MSE Coeff}_j = \left(\frac{1}{30} + \frac{1}{12}\right)\frac{1}{\sigma_j^2} = \frac{7}{60\,\sigma_j^2} = \frac{0.116667}{\sigma_j^2}$$
    (`28.6%` from `kinematics_delta_head["peg_in_hole"]` + `71.4%` from `wrench_out_head`, unchanged between Exp 2 and Exp 3A).
- **Interpretation Impact:** The shared Transformer backbone receives `1.4x` (`1 + 6/15`) wrench supervision in `peg_in_hole` relative to a non-duplicated state vector; wrench gains on `peg_in_hole` must therefore be interpreted alongside `compliant_prelift` (which has no state/wrench duplication). Per Experiment 3A controls, this duplication is **not** altered here.

---

## 3. Static-Channel Treatment (`std <= 1e-9`)

- **Affected Channels (8 total, all exact simulator-invariant `0.0` constants):**
  - `compliant_prelift` (`6` channels in `length_mm`): `ch01, ch04, ch06, ch09, ch20, ch21`.
  - `peg_in_hole` (`2` channels in `angle_deg`): `ch07, ch08`.
- **Verified Properties:**
  1. Excluded from `active_median_std` (`sigma_j > 1e-9`), preventing median collapse in `angle_deg`.
  2. Explicit positive scale assigned: `s_i = 0.25 * sigma_ref(G)` (`0.062960 mm` in `prelift` `length_mm`; `0.216273 deg` in `peg_in_hole` `angle_deg`).
  3. All-static group safety fallback: if `active.size == 0`, fallback `sigma_ref(G) = min_channel_std = 0.001` prevents division by zero or non-finite values.
  4. Prediction errors remain measurable (`(pred - 0) / s_i`), and scaling is strictly unit-invariant (`0.25 * alpha * sigma_ref`).

---

## 4. Physical-Group Aggregation

`HCTTMultiObjectiveLossV2._compute_channel_dynamics_loss()` reduces as `mean` across all `D` state channels (`1/23` per channel in `compliant_prelift`, `1/15` per channel in `peg_in_hole`), so **groups are implicitly weighted by channel count**:

| Task | Group | Channels (`n`) | Group Share (`n/D`) | `sigma_ref(G)` | Effective Scales `s_i` | Per-Ch MSE Coeff (`0.5 / (D * s_i^2)`) |
|---|---|---:|---:|---:|---|---|
| `compliant_prelift` | `length_mm` | 15 | `65.22%` | `0.251840` | `0.348707` (x4), `0.251840` (x4), `0.062960` (x7) | `0.1788` (x4), `0.3428` (x4), `5.4842` (x7) |
| `compliant_prelift` | `force_N` | 4 | `17.39%` | `1.354369` | `1.354011..1.354489` | `0.01185` each |
| `compliant_prelift` | `velocity_mps` | 4 | `17.39%` | `0.003341` | `0.003341` (x4) | `1947.47` each |
| `peg_in_hole` | `length_mm` | 3 | `20.00%` | `0.695341` | `0.695341, 0.660109, 2.781363` | `0.0689, 0.0765, 0.00431` |
| `peg_in_hole` | `velocity_mmps` | 3 | `20.00%` | `9.280185` | `9.280185, 9.162308, 21.440175` | `0.000387, 0.000397, 0.0000725` |
| `peg_in_hole` | `angle_deg` | 3 | `20.00%` | `0.865092` | `0.865092, 0.216273, 0.216273` | `0.0445, 0.7126, 0.7126` |
| `peg_in_hole` | `force_N` | 3 | `20.00%` | `0.852231` | `1.105901, 0.852231, 0.445001` | `0.0273, 0.0459, 0.1683` |
| `peg_in_hole` | `torque_Nm` | 3 | `20.00%` | `0.036527` | `0.023443, 0.036527, 0.052799` | `60.65, 24.98, 11.96` |

*(Note: Aggregation is intentionally left unchanged for Experiment 3A to isolate the channel-scaling variable.)*

---

## 5. Configuration Consistency (Diff vs. Experiment 2)

Automated key-by-key diff between `hctt256_experiment2_config_candidate.json` and `hctt256_exp3a_training_config_frozen.json` confirms **zero drift** in preserved fields (`parent_checkpoint_sha256`, `architecture`, `objective_v2` weights/hyperparameters/class-weighting, `task_sampler`, `training_schedule`, `splits`). Only `experiment_id`, `output_dir`, `checkpoint_dir`, `governance.approval_status`, `objective_v2.objective_version`, and `normalization.state_channel_scaling_policy` / `normalization_schema_version` changed.

---

## 6. Pre-Registered Experimental Acceptance Criteria (A Priori, Not Tuned on Val)

Compared against frozen `v1/best.pt` and `v2_1_resume_01/best.pt` on the 100 Stage 3 validation episodes:
- **Physical State MSE/RMSE (`H1, H3, H5, H10, H20`) & Individual Channels:**
  - *Accept:* Recover `peg_in_hole` H1/H20 state MSE at least $5\times$ below Exp 2 (`<= 8.5` at H1, `<= 25.0` at H20, target `<= v1` `5.39 / 9.60`) and `compliant_prelift` H1 state MSE `<= 0.015` (target `<= v1` `0.00485`), with `peg_in_hole` `ch03–ch05` and `prelift` `ch12–ch15` MSEs reduced without regressing `ch16–ch19`.
  - *Fail:* `peg_in_hole` H1 state MSE `> 10.0` or `compliant_prelift` H1 state MSE `> 0.025`.
- **Wrench MSE/RMSE:** Preserve `compliant_prelift` H1 wrench MSE `<= v1` (`0.00785`, target `<= 0.0060`) and `peg_in_hole` H1 wrench MSE `<= 0.095`.
- **System Identification:** Retain Friction $R^2$ gain over `v1` (`aggregate >= 0.45`, `prelift >= 0.55`); `compliant_prelift` Mass $R^2 >= 0.44$ (`peg_in_hole` constant `0.35 kg` mass RMSE `< 0.05` if stable).
- **Contact Mode:** Aggregate Macro-F1 `>= 0.818`, `FirstContact` F1 `>= 0.65`, and `peg_in_hole` `Sliding` F1 improved above Exp 2 (`> 0.193`, target `>= 0.40`).
- **OOD & Uncertainty:** Within-task OOD AUROC `>= 0.68` (`prelift`) and `>= 0.78` (`peg_in_hole`), positive uncertainty-error Pearson/Spearman correlation (`>= 0.60` aggregate), `UNCALIBRATED_PRETRAINING` preserved.

---

## 7. Governance & Checkpoint Integrity Confirmation

- **Checkpoint SHA-256 Hashes (Unchanged):**
  - `v1/best.pt`: `66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`
  - `v2_1_resume_01/best.pt`: `9117fcde10debc247f43491f11289d488aefa20fe70a0efe8d352fbb64cd7cff`
  - `v2_1_resume_01/last.pt`: `446f55329965a3a80cfb81f178d5b5599a1fc17279980e20c0c3071b3c80bae9`
- **Confirmations:** Design-only review; zero training, backpropagation, optimizer updates, checkpoint mutation, authorization creation, or `calib`/`test`/`holdout` access occurred (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`).
