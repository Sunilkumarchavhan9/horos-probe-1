# HOROS PROBE-1 — HCTT-256 Experiment 3A Post-Training Forensic Audit

**Final Status:** `EXPERIMENT3A_FORENSIC_AUDIT_COMPLETE`  
**Repository:** `C:\projects\horos-probe-1`  
**Experiment ID:** `hctt256_stage3_exp3a_unit_invariant_state_scaling_v2`  
**Device:** `cuda` (NVIDIA RTX 4050 Laptop GPU, 6m15s)  
**Checkpoints Audited (Read-Only):**
- Parent: `Research-002/experiments/hctt256_first_training/checkpoints/v1/best.pt`
- Exp 3A Best (Epoch 1): `Research-002/experiments/hctt256_third_training/checkpoints/exp3a_v2/best.pt`
- Exp 3A Last (Epoch 9): `Research-002/experiments/hctt256_third_training/checkpoints/exp3a_v2/last.pt`

---

## 1. Phase 1 — Checkpoint & Report Integrity

All SHA-256 digests and provenance bindings match the frozen configuration, training report, and consumed single-run authorization (`AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-02`), and remained invariant before and after read-only evaluation:

- **Parent `v1/best.pt` SHA-256:** `66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`
- **Exp 3A `best.pt` SHA-256:** `59f3b5a644dd385179d1dec4b7c00b29d3cc062e1cd0a0a263a75040a7c9d278` (epoch `1`, `global_step = 658`, `val_loss = 0.949670`, `epochs_no_improve = 0`)
- **Exp 3A `last.pt` SHA-256:** `a155d61810271db4c82202f203714e9d0fa6f4c060ac7a9e877de6d5aac240fb` (epoch `9`, `global_step = 5922`, `val_loss = 1.289645`, `best_epoch = 1`, `best_val_loss = 0.949670`, `epochs_no_improve = 8`)
- **`config_sha256_match`:** `true` | **`objective_sha256_match`:** `true` | **`auth_consumed`:** `true` (`2026-12-10T12:52:56.821297Z`).

See `Research-002/experiments/hctt256_third_training/diagnostics/exp3a_optimizer_and_scheduler_diagnostics.json`.

---

## 2. Phase 2 — Learning Rate, Optimizer & Early-Stopping Evidence

Inspection of `Research-002/src/world_model_vnext/trainer.py` (lines 582–602 and 1789–1843) reveals:

1. **Recorded `lr` vs. Actual Epoch `lr`:**
   - `AdamW` is initialized with `lr = 0.0003`, `weight_decay = 0.01`, `betas = (0.9, 0.999)` in a **single parameter group** (`151` tensors, no bias/LayerNorm weight-decay exclusion).
   - `initialize_from_parent_checkpoint()` loads `model_state_dict` only; `AdamW` starts with **zeroed first/second moments** (`exp_avg`, `exp_avg_sq`).
   - `SequentialLR([LinearLR(start_factor=0.1, end_factor=1.0, total_iters=3), CosineAnnealingLR(T_max=37, eta_min=1e-5)], milestones=[3])` steps **once per epoch after all 658 batches** (line 1806), and `history.append({"lr": ...})` (line 1828) reads `lr` **after** `scheduler.step()`.
   - Therefore, the **actual LR used during Epoch 1 was `3.0e-5`**, not `1.2e-4`!

| Epoch | Actual LR Used During Epoch | Recorded Post-Epoch LR | Train Loss | Val Loss |
| :---: | :---: | :---: | :---: | :---: |
| 1 (`best.pt`) | **`3.000e-5`** | `1.200e-4` | **`1.387148`** | **`0.949670`** |
| 2 | `1.200e-4` (4× Ep 1) | `2.100e-4` | `1.511435` | `1.358636` |
| 3 | `2.100e-4` (7× Ep 1) | `3.000e-4` | `1.961269` | `1.609127` |
| 4 | **`3.000e-4`** (10× Ep 1) | `2.995e-4` | **`2.244889`** | **`1.768159`** |
| 5 | `2.995e-4` | `2.979e-4` | `2.117420` | `1.649010` |
| 6 | `2.979e-4` | `2.953e-4` | `2.126842` | `1.251288` |
| 7 | `2.953e-4` | `2.917e-4` | `1.734203` | `1.161546` |
| 8 | `2.917e-4` | `2.871e-4` | `1.573611` | `1.435265` |
| 9 (`last.pt`) | `2.871e-4` | `2.816e-4` | `1.779882` | `1.289645` |

2. **Key Finding:** Both `train_loss` (+61.8% from Ep 1 to Ep 4) and `val_loss` (+86.2% from Ep 1 to Ep 4) degraded monotonically as LR jumped 10× from `3e-5` to `3e-4`. This proves **optimizer/LR destabilization of the converged `v1/best.pt` initialization**, not dataset overfitting.
3. **Early Stopping:** Correctly tracked `epochs_no_improve = 8`, halted at Epoch 9, and restored Epoch 1 `best.pt` for final evaluation.

---

## 3. Phase 3 — Task-Stratified Loss Decomposition (`v1` -> `best` -> `last`)

Read-only `torch.no_grad()` evaluation under the Exp 3A v2.1 objective on the Stage 3 validation split (`compliant_prelift` vs. `peg_in_hole`):

| Component | Prelift (`v1`) | Prelift (`Ep 1`) | Prelift (`Ep 9`) | PIH (`v1`) | PIH (`Ep 1`) | PIH (`Ep 9`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `l_state_dynamics` | `2.9573` | **`0.0631`** | `0.6260` | `5.4299` | `0.3528` | **`0.2144`** |
| `l_wrench_dynamics` | `1.3230` | **`0.9291`** | `2.5012` | `5.0341` | `0.2505` | **`0.2014`** |
| `l_mode_focal` | `0.0229` | `0.0267` | `0.0263` | `0.1072` | `0.0935` | **`0.0798`** |
| `l_sys_id_friction` | `0.6056` | `0.6120` | `0.6055` | `0.7778` | `0.7798` | **`0.7090`** |
| `l_sys_id_mass` | `0.5502` | `0.5529` | `0.5583` | `0.0000` | `0.0000` | `0.0000` |
| `l_state_uncertainty` | `0.0725` | `0.1224` | `0.1574` | `0.0996` | `0.1539` | `0.0994` |
| `l_wrench_uncertainty` | `0.5843` | `0.2335` | `0.1371` | `0.0848` | `0.1591` | `0.1536` |
| **`loss_total`** | `2.8102` | **`1.1426`** | **`2.2022`** | `5.7688` | `0.8183` | **`0.6683`** |

**Critical Diagnosis:**
- **Aggregate `val_loss` rose from Epoch 1 to Epoch 9 almost entirely because `compliant_prelift` `loss_total` nearly doubled (`1.1426 -> 2.2022`)**, driven by `l_wrench_dynamics` (+169%: `0.9291 -> 2.5012`) and `l_state_dynamics` (+892%: `0.0631 -> 0.6260`).
- On **`peg_in_hole`**, normalized `loss_total` fell (`0.8183 -> 0.6683`), `l_mode_focal` and `l_sys_id_friction` improved, **yet physical H1 state MSE degraded severely (`5.9236 -> 22.4680`)** — indicating the backbone drift at `3e-4` sacrificed physical-unit accuracy on high-amplitude kinematic channels.

---

## 4. Phase 4 — Checkpoint Parameter Deltas & Output Shifts

From `Research-002/experiments/hctt256_third_training/diagnostics/exp3a_checkpoint_parameter_delta.json`:

- **Epoch 1 (`best.pt`) stayed close to `v1/best.pt`:**
  - Transformer layers `layers.0..4` shifted only **`2.68% – 2.96%`** relative L2 (`delta_l2 ≈ 1.06 – 1.19`).
  - `kinematics_delta_head` shifted only **`0.84%`**; `latent_friction_head` shifted **`1.51%`**.
  - Uncertainty heads (`kinematics_logvar_head` `6.65%`, `wrench_logvar_head` `5.72%`, `epistemic_trust_head` `11.43%`) moved fastest to re-center log-variances from `v1` (`state_logvar` `-6.35 -> -4.62` on prelift, `-5.06 -> -2.43` on PIH).
- **By Epoch 9 (`last.pt`), `3e-4` LR caused massive parameter drift:**
  - `epistemic_trust_head`: **`75.45%`** relative L2 (`4.9730` L2).
  - `contact_mode_head`: **`50.22%`** relative L2 (`4.2486` L2).
  - `wrench_logvar_head`: **`38.04%`** | `kinematics_logvar_head`: **`33.60%`** | `kinematics_delta_head`: **`30.66%`** | `latent_friction_head`: **`30.14%`**.
  - Every Transformer layer (`layers.0..4`) drifted **`29.0% – 29.9%`** relative L2 (`~11.4 – 12.0` L2 norm)!

---

## 5. Phase 5 — Stage 3 Validation Comparison (`best.pt` vs. `last.pt`)

Evaluated read-only on the identical 100 Stage 3 validation episodes (`2,500` windows). *(Repeated-use disclosure: validation split reused strictly for diagnostic comparison; calibration/test/holdout remain untouched.)*

| Metric | Prelift (`best` / `last`) | PIH (`best` / `last`) | Aggregate (`best` / `last`) |
| :--- | :---: | :---: | :---: |
| **H1 State MSE** | **`0.0118`** / `0.0220` | **`5.9236`** / `22.4680` | **`3.5589`** / `13.4896` |
| **H5 State MSE** | **`0.0061`** / `0.0093` | **`8.4000`** / `21.9644` | **`5.2023`** / `13.6006` |
| **H20 State MSE** | **`0.0103`** / `0.0434` | **`9.3088`** / `10.7360` | **`8.5339`** / `9.8450` |
| **H1 Wrench MSE** | **`0.0181`** / `0.0693` | **`0.0879`** / `0.1247` | **`0.0600`** / `0.1025` |
| **Contact Macro-F1** | `0.7593` / **`0.7725`** | `0.6149` / **`0.6300`** | `0.7993` / **`0.8127`** |
| **FirstContact F1** | `0.0000` / `0.0000` | `0.6372` / **`0.6584`** | `0.6372` / **`0.6584`** |
| **Sliding F1** | **`0.9169`** / `0.9077` | `0.1976` / **`0.2815`** | **`0.8761`** / `0.8668` |
| **Impact F1** | `0.9231` / **`1.0000`** | **`0.2990`** / `0.2667` | `0.5494` / **`0.6033`** |
| **Friction $R^2$** | **`0.4528`** / `0.4459` | `0.0521` / **`0.1848`** | `0.3029` / **`0.3561`** |
| **Mass $R^2$** | **`0.4382`** / `0.3789` | `N/A` | **`0.5486`** / `0.4436` |
| **OOD AUROC** | **`0.6231`** / `0.4287` | **`0.8918`** / `0.7809` | **`0.6624`** / `0.5897` |
| **ECE** | `0.1224` / **`0.1184`** | `0.1499` / **`0.0864`** | `0.1404` / **`0.0972`** |

---

## 6. Phase 6 — Research Conclusions

### Confirmed Root Causes
1. **Peak LR `3e-4` with cold-start AdamW is ~10× too aggressive for fine-tuning `v1/best.pt`:** Epoch 1 actually ran at `3e-5` (achieving `val_loss = 0.9497`), whereas ramping LR to `1.2e-4 -> 3.0e-4` caused both `train_loss` (+62%) and `val_loss` (+86%) to surge and drifted Transformer layers by ~30% L2.
2. **Task-asymmetric divergence under high LR:** `compliant_prelift` `l_wrench_dynamics` (+169%) and `l_state_dynamics` (+892%) blew up after Epoch 1, driving the early-stopping trigger while `peg_in_hole` traded physical state accuracy (`5.92 -> 22.47`) for lower focal/friction loss.

### Strongly Supported Hypotheses
1. **Why Epoch 1 regressed vs. `v1` on Macro-F1 (`0.8331 -> 0.7993`) and Friction $R^2$ (`0.3331 -> 0.3029`):** One single epoch at `3e-5` only moved `kinematics_delta_head` by `0.84%` and `latent_friction_head` by `1.51%`, while uncertainty heads moved `5.7%–11.4%` to re-center log-variances under the new `v2.1` objective. Subsequent epochs could not settle because LR jumped 4×–10× instead of staying in the `3e-5`–`5e-5` fine-tuning regime.

### Unresolved Hypotheses
1. Whether `compliant_prelift` `H1_wrench_mse` (`0.0078` in `v1` vs `0.0181` in Exp 3A Ep 1) reflects initial log-variance re-centering or an interaction between `bounded_relative_group_std` state scaling and the fixed `weight_wrench_dynamics = 0.5`.
