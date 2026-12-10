# HOROS PROBE-1 — HCTT-256 Experiment 3A Design Specification: State-Dynamics Channel Scaling

**Status:** `READY_FOR_HUMAN_REVIEW` *(Design-Only Proposal — No Training Authorized)*  
**Proposed Experiment ID:** `hctt256_stage3_exp3a_bounded_state_scaling_v1`  
**Config Proposal:** `Research-002/experiments/hctt256_third_training/design/hctt256_exp3a_config_proposal.json`  
**Parent Checkpoint:** `Research-002/experiments/hctt256_first_training/checkpoints/v1/best.pt` (`SHA-256: 66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`)

---

## 1. Phase 1 — Read-Only Forensic Channel Audit

### Code-Path Summary
- `HCTTWorldModel.forward()` (`Research-002/src/world_model_vnext/hctt.py:536–538`) predicts physical state deltas and computes `pred_next_states = anchor_state + torch.cumsum(pred_state_deltas, dim=1)` directly in raw physical units.
- `HCTTMultiObjectiveLossV2._compute_channel_dynamics_loss()` (`Research-002/src/world_model_vnext/losses_v2.py:336–346`) computes `norm_diff = (pred - target) / torch.clamp(channel_std, min=1e-6)` and `norm_sq_err = norm_diff ** 2`, effectively scaling each channel's squared error by `1 / std^2` (`min_channel_std = 0.001`).
- Channel semantics and physical units are verified directly from `Research-002/src/selection_aware/counterfactual_rollout.py:78–108`, `Research-002/src/environment/compliant_prelift_env.py`, and `Research-002/src/environment/peg_in_hole_env.py`.
- **Engineering Tolerances:** `Research-002/src/world_model_vnext/contracts.py` defines **no** per-channel engineering error tolerances (`UNAVAILABLE_IN_REPO` for all 23+15 channels).

### Table 1A: `compliant_prelift` State Channels (23D)

| Ch | Semantic Name | Unit | Physical Meaning | Train Std | Current Scale (`1/std²`) | Rel. Weight (% of Sum) | Exp 1 MSE | Exp 2 MSE | Eng. Tolerance |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 0 | `finger_pos[0,0]` | `mm` | Finger 0 x-position | `0.578567` | `2.987` | `0.000047%` | `0.000120` | `0.035774` | `UNAVAILABLE_IN_REPO` |
| 1 | `finger_pos[0,1]` | `mm` | Finger 0 y-position (static) | `0.001000` | `1,000,000.0` | `15.68%` | `0.000013` | `0.000000` | `UNAVAILABLE_IN_REPO` |
| 2 | `finger_pos[0,2]` | `mm` | Finger 0 z-position | `0.244685` | `16.703` | `0.00026%` | `0.005303` | `0.014905` | `UNAVAILABLE_IN_REPO` |
| 3 | `finger_pos[1,0]` | `mm` | Finger 1 x-position | `0.578567` | `2.987` | `0.000047%` | `0.000076` | `0.035687` | `UNAVAILABLE_IN_REPO` |
| 4 | `finger_pos[1,1]` | `mm` | Finger 1 y-position (static) | `0.001000` | `1,000,000.0` | `15.68%` | `0.000006` | `0.000001` | `UNAVAILABLE_IN_REPO` |
| 5 | `finger_pos[1,2]` | `mm` | Finger 1 z-position | `0.244685` | `16.703` | `0.00026%` | `0.005216` | `0.015922` | `UNAVAILABLE_IN_REPO` |
| 6 | `finger_pos[2,0]` | `mm` | Finger 2 x-position (static) | `0.001000` | `1,000,000.0` | `15.68%` | `0.000003` | `0.000001` | `UNAVAILABLE_IN_REPO` |
| 7 | `finger_pos[2,1]` | `mm` | Finger 2 y-position | `0.578567` | `2.987` | `0.000047%` | `0.000078` | `0.035794` | `UNAVAILABLE_IN_REPO` |
| 8 | `finger_pos[2,2]` | `mm` | Finger 2 z-position | `0.244685` | `16.703` | `0.00026%` | `0.005196` | `0.015815` | `UNAVAILABLE_IN_REPO` |
| 9 | `finger_pos[3,0]` | `mm` | Finger 3 x-position (static) | `0.001000` | `1,000,000.0` | `15.68%` | `0.000003` | `0.000001` | `UNAVAILABLE_IN_REPO` |
| 10 | `finger_pos[3,1]` | `mm` | Finger 3 y-position | `0.578567` | `2.987` | `0.000047%` | `0.000099` | `0.035844` | `UNAVAILABLE_IN_REPO` |
| 11 | `finger_pos[3,2]` | `mm` | Finger 3 z-position | `0.244685` | `16.703` | `0.00026%` | `0.005255` | `0.015413` | `UNAVAILABLE_IN_REPO` |
| 12 | `finger_fn[0]` | `N` | Finger 0 normal force | `1.440462` | `0.482` | `0.0000076%` | `0.003499` | `0.248049` | `UNAVAILABLE_IN_REPO` |
| 13 | `finger_fn[1]` | `N` | Finger 1 normal force | `1.440345` | `0.482` | `0.0000076%` | `0.003283` | `0.248386` | `UNAVAILABLE_IN_REPO` |
| 14 | `finger_fn[2]` | `N` | Finger 2 normal force | `1.440052` | `0.482` | `0.0000076%` | `0.003398` | `0.247566` | `UNAVAILABLE_IN_REPO` |
| 15 | `finger_fn[3]` | `N` | Finger 3 normal force | `1.440347` | `0.482` | `0.0000076%` | `0.003633` | `0.248142` | `UNAVAILABLE_IN_REPO` |
| 16 | `delta_dot_t[0]` | `m/s` | Finger 0 slip velocity | `0.003257` | `94,268.0` | `1.48%` | `0.000017` | `0.000002` | `UNAVAILABLE_IN_REPO` |
| 17 | `delta_dot_t[1]` | `m/s` | Finger 1 slip velocity | `0.003257` | `94,268.0` | `1.48%` | `0.000003` | `0.000002` | `UNAVAILABLE_IN_REPO` |
| 18 | `delta_dot_t[2]` | `m/s` | Finger 2 slip velocity | `0.003257` | `94,268.0` | `1.48%` | `0.000005` | `0.000001` | `UNAVAILABLE_IN_REPO` |
| 19 | `delta_dot_t[3]` | `m/s` | Finger 3 slip velocity | `0.003257` | `94,268.0` | `1.48%` | `0.000004` | `0.000001` | `UNAVAILABLE_IN_REPO` |
| 20 | `obj_pos[0]` | `mm` | Object CoM x-pos (static) | `0.001000` | `1,000,000.0` | `15.68%` | `0.000005` | `0.000000` | `UNAVAILABLE_IN_REPO` |
| 21 | `obj_pos[1]` | `mm` | Object CoM y-pos (static) | `0.001000` | `1,000,000.0` | `15.68%` | `0.000003` | `0.000000` | `UNAVAILABLE_IN_REPO` |
| 22 | `obj_pos[2]` | `mm` | Object CoM z-position | `0.043798` | `521.3` | `0.0082%` | `0.005994` | `0.003927` | `UNAVAILABLE_IN_REPO` |

### Table 1B: `peg_in_hole` State Channels (15D)

| Ch | Semantic Name | Unit | Physical Meaning | Train Std | Current Scale (`1/std²`) | Rel. Weight (% of Sum) | Exp 1 MSE | Exp 2 MSE | Eng. Tolerance |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 0 | `peg_pos[0]` | `mm` | Peg x-position | `0.693770` | `2.078` | `0.00010%` | `0.066667` | `0.099214` | `UNAVAILABLE_IN_REPO` |
| 1 | `peg_pos[1]` | `mm` | Peg y-position | `0.660143` | `2.295` | `0.00011%` | `0.040279` | `0.063774` | `UNAVAILABLE_IN_REPO` |
| 2 | `peg_pos[2]` | `mm` | Peg z-position (insertion) | `8.002914` | `0.0156` | `0.00000078%` | `0.172411` | `1.167857` | `UNAVAILABLE_IN_REPO` |
| 3 | `peg_vel[0]` | `mm/s` | Peg x-velocity | `9.280687` | `0.0116` | `0.00000058%` | `40.215284` | `192.914017` | `UNAVAILABLE_IN_REPO` |
| 4 | `peg_vel[1]` | `mm/s` | Peg y-velocity | `9.162280` | `0.0119` | `0.00000060%` | `24.608338` | `140.996727` | `UNAVAILABLE_IN_REPO` |
| 5 | `peg_vel[2]` | `mm/s` | Peg z-velocity | `26.050969` | `0.00147` | `0.000000074%` | `60.400371` | `952.150499` | `UNAVAILABLE_IN_REPO` |
| 6 | `peg_rot[0]` | `deg` | Peg roll angle | `0.865092` | `1.336` | `0.000067%` | `0.000836` | `0.000003` | `UNAVAILABLE_IN_REPO` |
| 7 | `peg_rot[1]` | `deg` | Peg pitch angle (static) | `0.001000` | `1,000,000.0` | `49.92%` | `0.000549` | `0.000000` | `UNAVAILABLE_IN_REPO` |
| 8 | `peg_rot[2]` | `deg` | Peg yaw angle (static) | `0.001000` | `1,000,000.0` | `49.92%` | `0.000841` | `0.000000` | `UNAVAILABLE_IN_REPO` |
| 9 | `wrench[0]` | `N` | Contact force Fx | `1.084194` | `0.851` | `0.000042%` | `0.489180` | `1.140249` | `UNAVAILABLE_IN_REPO` |
| 10 | `wrench[1]` | `N` | Contact force Fy | `0.850903` | `1.381` | `0.000069%` | `0.221250` | `0.714680` | `UNAVAILABLE_IN_REPO` |
| 11 | `wrench[2]` | `N` | Contact force Fz | `0.443367` | `5.087` | `0.00025%` | `0.269160` | `0.214590` | `UNAVAILABLE_IN_REPO` |
| 12 | `wrench[3]` | `N·m` | Contact torque Tx | `0.023404` | `1,825.7` | `0.091%` | `0.000900` | `0.000440` | `UNAVAILABLE_IN_REPO` |
| 13 | `wrench[4]` | `N·m` | Contact torque Ty | `0.035522` | `792.5` | `0.040%` | `0.001128` | `0.000909` | `UNAVAILABLE_IN_REPO` |
| 14 | `wrench[5]` | `N·m` | Contact torque Tz | `0.051857` | `371.9` | `0.019%` | `0.003238` | `0.002071` | `UNAVAILABLE_IN_REPO` |

---

## 2. Phase 2 — Analytical Evaluation of Candidate Scaling Methods

| Candidate | Mathematical Definition | Sensitivity to Small `std` | Sensitivity to Large `std` | Both-Task Compatibility & Risks |
|---|---|---|---|---|
| **A. Existing Inverse-Variance (`min_std=0.001`)** | `s_c = max(std_c, 0.001)`, weight `1/s_c²` | **Extreme:** `1e6` weight on static channels (`94%–99.8%` of sum) | **Severe suppression:** `ch05` weighted `6.79e8x` below floor | Confirmed root cause of Exp 2 state regression |
| **B. Engineering-Tolerance Scaling** | `L = mean(((pred - target) / tol_c)²)` | Depends on `tol_c` | Depends on `tol_c` | **Blocked:** No per-channel tolerances exist in `contracts.py`; inventing tolerances violates scientific protocol |
| **C. Bounded Train-Only Statistical Scaling** | `s_c = clip(std_c, s_min, s_max)` (`[0.1, 5.0]`), weight `1/s_c²` | **Bounded:** `s_min=0.1` caps max weight at `100.0` (`10,000x` lower than A) | **Bounded:** `s_max=5.0` floors weight at `0.04` (`27.1x` boost on `ch05`) | **Fully compatible:** Single policy change, train-only provenance, max dynamic range `2,500x` vs `6.79e8x` |
| **D. Explicit Channel-Group Scaling** | `s_c = group_scale[group(c)]` | Eliminated if grouped | Eliminated if grouped | Introduces 4–5 free group weights per task, risking validation overfitting |

### Primary Recommendation: **Candidate C — Bounded Training-Only Statistical Scaling (`[s_min, s_max] = [0.1, 5.0]`)**
1. Directly fixes the `6.79 × 10^8` dynamic-range distortion of `min_channel_std = 0.001` without inventing ungrounded engineering tolerances (Candidate B) or multi-group hyperparameters (Candidate D).
2. Preserves `HCTTMultiObjectiveLossV2`'s exact Gaussian NLL + MSE + bounded logvar prior formulation and train-only SHA-256 provenance.
3. Leaves `wrench` scaling (`min_channel_std = 0.001`) unchanged so the **+31.1% H1 wrench improvement** in `compliant_prelift` is not disturbed.

---

## 3. Phase 3 — Controlled Experiment 3A Plan

- **Parent Initialization:** Frozen Experiment 1 `v1/best.pt` (`66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`). Do **not** initialize from `v2.1`.
- **Fixed Variables (Identical to Experiment 2):** HCTT-256 architecture (`5,440,353` params), Stage 3 `train/val` splits (`700/100`), seed `3402026`, `oversample_smaller` sampler, schedule (`40` epochs, `batch_size=32`, `lr=3e-4 -> 1e-5`, `patience=8`), all non-state-dynamics weights (`wrench=0.5`, `mode_focal=1.0`, `sys_id=0.5/0.5`, `unc=0.1`), and `effective_number` class weights (`beta=0.999`, `cap=10.0`).
- **Single Changed Variable:** State-dynamics channel-scaling policy (`min_state_channel_std = 0.1`, `max_state_channel_std = 5.0`), under new experiment ID `hctt256_stage3_exp3a_bounded_state_scaling_v1`, isolated directories `runs/exp3a_v1` & `checkpoints/exp3a_v1`, and a separate single-use human-approved authorization.

---

## 4. Phase 4 — Pre-Registered Evaluation Protocol & Risks

- **Comparisons:** Frozen `v1/best.pt` vs. Frozen `v2_1_resume_01/best.pt` vs. Experiment 3A `best.pt` on the identical 100 Stage 3 validation episodes (`val_split_sha256 = abb61490...`) in raw physical units (`run_hctt256_exp2_validation.py`).
- **Pre-Registered Metrics:** Per-task (`compliant_prelift`, `peg_in_hole`) State & Wrench MSE/RMSE at `H = {1, 3, 5, 10, 20}`, per-channel MSE/RMSE/bias/variance for all 23+15 channels, Contact Macro-F1 + per-class P/R/F1 + `Sliding` confusion, Friction $R^2$/RMSE, Mass $R^2$/RMSE (`compliant_prelift` only; `peg_in_hole` mass constant `0.35 kg`), OOD AUROC, and uncertainty-error correlation.
- **Validation Reuse Risk:** Repeatedly tuning `s_min`/`s_max` against the 100-episode Stage 3 `val` split risks validation overfitting; `[0.1, 5.0]` is fixed *a priori* from `train`-only channel stds and must not be grid-searched on `val`.
- **Unresolved Question:** Whether `state_dynamics` weight (`0.5` vs `1.0+`) also needs adjustment in a subsequent Experiment 3B if `[0.1, 5.0]` alone recovers `peg_in_hole` state MSE only partially.

---

## 5. Phase 5 — Governance & Integrity Confirmation

- `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`.
- Verified checkpoint hashes (untouched):
  - `v1/best.pt`: `66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`
  - `v2_1_resume_01/best.pt`: `9117fcde10debc247f43491f11289d488aefa20fe70a0efe8d352fbb64cd7cff`
  - `v2_1_resume_01/last.pt`: `446f55329965a3a80cfb81f178d5b5599a1fc17279980e20c0c3071b3c80bae9`
- Zero training, backpropagation, optimizer updates, checkpoint mutation, calibration, test, or holdout access occurred.
