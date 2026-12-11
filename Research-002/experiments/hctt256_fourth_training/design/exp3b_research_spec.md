# HOROS PROBE-1 — HCTT-256 Experiment 3B Research Specification

**Experiment ID:** `hctt256_stage3_exp3b_conservative_lr_v1`  
**Branch:** `research/probe1-exp3b-conservative-lr`  
**Status:** `PENDING_HUMAN_APPROVAL` (Preparation Only — No Training Executed)

---

## 1. Scientific Hypothesis

**Hypothesis:**  
> *The Exp3A unit-invariant normalization (`bounded_relative_group_std`, `active_std_eps = 0.0`) can be more useful when fine-tuning preserves the pretrained Transformer's representations through a much more conservative learning-rate schedule.*

*(This is an empirical hypothesis under test, not a proven conclusion.)*

---

## 2. Research Objective

Isolate the effect of a conservative fine-tuning learning-rate schedule when adapting frozen Experiment 1 (`v1/best.pt`) to the Experiment 3A unit-invariant objective (`hctt256_objective_v2.1_exp3a_unit_invariant_proposal`), avoiding the Epoch 2–4 destabilization and ~30% Transformer backbone drift observed in Experiment 3A.

---

## 3. Frozen Variables (Identical to Experiment 3A)

- **Architecture:** HCTT-256 (`HOROS-WM-vNext-alpha`, `d_model=256`, `6` layers, `8` heads, `5,440,353` params).
- **Parent Initialization:** Frozen `v1/best.pt` (`66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`, weights-only).
- **Normalization Policy:** `bounded_relative_group_std` (`active_std_eps=0.0`, `lower_ratio=0.25`, `upper_ratio=4.0`), schema `hctt256_train_only_norm_v1.4_unit_invariant_state`.
- **Objective & Weights:** `hctt256_objective_v2.1_exp3a_unit_invariant_proposal` (`9e51f86b800c23bb30667c30a0037422076aa51c734b22056157b1557bc6641b`).
- **Dataset & Splits:** Stage 3 `700` train episodes (`9c834469db58b35a00e7ecfbe1de47f01c2fb8208d3df4619ae110e735eb0a05`) / `100` val episodes (`abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e`). Calibration/test/holdout untouched.
- **Sampler & Training Controls:** `oversample_smaller`, `batch_size=32`, `seed=3402026`, `weight_decay=0.01`, `grad_clip_norm=1.0`, `early_stopping_patience=8`, `epochs=40`, single AdamW parameter group (no differential LRs), fresh optimizer state.

---

## 4. Changed Variable (Primary Experimental Lever)

| Parameter | Experiment 3A | Experiment 3B |
| :--- | :---: | :---: |
| Initial actual LR (Epoch 1) | `3.0e-5` | `3.0e-5` |
| Peak LR | `3.0e-4` | **`5.0e-5`** |
| Minimum LR | `1.0e-5` | **`5.0e-6`** |
| Warmup epochs | `3` | **`5`** (`3.0e-5 -> 5.0e-5` at Ep 6) |
| Post-warmup cosine decay | `37` epochs (`3e-4 -> 1e-5`) | **`35` epochs** (`5e-5 -> 5e-6`) |

---

## 5. Expected Risks

1. Peak LR `5e-5` may adapt `contact_mode_head` and `latent_friction_head` more slowly if 40 epochs are insufficient under `patience = 8`.
2. `compliant_prelift` `H1_wrench_mse` (`0.0078` in `v1` vs `0.0181` in Exp 3A Ep 1) may still require separate objective-weight study if conservative LR alone does not recover it.

---

## 6. Evaluation Plan & Acceptance / Rejection Criteria

Evaluate both `exp3b_v1/best.pt` and `exp3b_v1/last.pt` on the identical 100-episode (`2,500`-window) Stage 3 validation split, stratified separately by `compliant_prelift` and `peg_in_hole`, comparing against Experiment 1 (`v1/best.pt`), Experiment 3A best (`epoch 1`), and Experiment 3A last (`epoch 9`).

- **Acceptance:**
  1. Best checkpoint epoch advances meaningfully beyond Epoch 1 without Epoch 2–4 `train_loss` surge.
  2. Improves over Experiment 3A (`epoch 1`) on `compliant_prelift` wrench MSE, Contact Macro-F1, and Friction $R^2$ while preserving Exp 3A's state-MSE and `peg_in_hole` OOD AUROC gains.
  3. Transformer backbone parameter drift remains bounded relative to Exp 3A `last.pt` (`~29%–30%` L2).
- **Rejection / Escalation:**
  - If `val_loss` still peaks at Epoch 1 or `compliant_prelift` wrench/state diverges during Epochs 2–6 even at `3e-5 -> 5e-5`, escalate to differential LR or objective-weight re-audit (Exp 3C).
