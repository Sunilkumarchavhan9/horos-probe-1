# HOROS PROBE-1 — HCTT-256 First World Model Training Readiness Audit

**Status:** `READY_FOR_HUMAN_TRAINING_AUTHORIZATION`  
**Governance:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0` (no training or simulator rollouts executed).

## 1. HCTT-256 Implementation Audit

- **Architecture (`Research-002/src/world_model_vnext/hctt.py`):**
  - 6-layer Pre-LN Transformer decoder (`d_model=256`, `num_heads=8`, `d_head=32`, `ffn_mult=4`, `dropout=0.1`, 1D RoPE `theta=10000.0`).
  - **Exact parameter count:** `5,440,353` total / `5,440,353` trainable parameters.
  - Separate task projections for `compliant_prelift` (`state_dim=23`, `action_dim=5`) and `peg_in_hole` (`state_dim=15`, `action_dim=6`), shared 6D wrench projection, causal self-predicted mode feedback (`prev_mode_probs=None` triggers 2-pass causal mode prior), and attention-pooled causal history representation.
  - **Heads:** kinematics delta + logvar, 6-axis wrench + logvar, 5-class operational mode (`0..4`), latent friction `mu` and mass `kg` (`softplus + 1e-4`), epistemic trust score, and conformal quantile buffers (`trust_calibrated=False`).
  - **Loss (`losses.py`):** `1.0*L_sim_dynamics + 0.5*L_mode_focal + 0.25*L_sys_id + 0.10*L_distill` (`L_distill = 0.0, distillation_active = False` when `teacher_representations=None`).
  - **B1–B4 Baselines & Evaluation:** Frozen Phase 3.4 checkpoints (`checkpoints/phase3_4/`) and `HCTTReadOnlyEvaluator` (`evaluator.py`) support multi-horizon MSE/RMSE, Macro-F1, latent `mu`/`mass` $R^2$, ECE, AURC, conformal coverage, and episode-cluster bootstrap.

## 2. Real Dataset Audit (Kept Strictly Separate)

### A. Stage 3 Production Dataset (`Research-002/experiments/stage3_production/`)
- **Training NPZs (`training/`):** `1,000` clean episodes (`500` `compliant_prelift` length `20`, `500` `peg_in_hole` length `30`), `0` duplicates, `0` corrupt/non-finite samples, `0` privileged keys.
- **Disjoint Splits (`stage34_episode_split_manifest.json`, `cross_split_overlap_verified_zero: true`):**
  - `train`: `700` episodes (`350` prelift, `350` peg_in_hole) -> `17,500` sliding windows (`7,000` prelift + `10,500` peg_in_hole).
  - `val`: `100` episodes (`50` prelift, `50` peg_in_hole) -> `2,500` sliding windows (`1,000` prelift + `1,500` peg_in_hole).
  - `calib`: `100` episodes (`50` prelift, `50` peg_in_hole).
  - `test`: `100` episodes (`50` prelift, `50` peg_in_hole).
  - Reserve pool locked: `300` (`0` consumed).
- **Horizons `(1, 3, 5, 10, 20)`:** Supported via `masked_sliding` (`future_mask`). Note: `compliant_prelift` has episode length `20`, so H=20 has `350` train / `50` val valid windows at `anchor_step=0` (`0` strict 10-step-history + H=20 windows).

### B. Phase 3.4 / 3.7.2 & P64-Compatible Datasets (Separate)
- **Phase 3.4 (`datasets/phase3_4/`):** `6` packed NPZ files (`60` episodes each; B1–B4 baseline datasets). Not combined with Stage 3.
- **Phase 3.7.2 (`datasets/phase3_7_2/`):** `6` packed NPZ files (`40` or `60` episodes each). Not combined with Stage 3.
- **P64-compatible active-probe dataset:** `0` episodes on disk (`EXECUTION_AUTHORIZED = 0`).

## 3. Blockers Found & Fixes Implemented

- **Blocker 1 (Missing reproducible training orchestrator):** Added `Research-002/src/world_model_vnext/trainer.py` (`HCTTTrainingConfig`, `HCTTExperimentTrainer`, deterministic multi-task batch interleaving, AdamW + LinearLR warmup + CosineAnnealingLR, grad clipping `1.0`, full checkpoint save/resume, split SHA-256 verification, and fail-closed governance gate) and `Research-002/scripts/train_hctt256.py`.
- **Compute Note:** Local Python is `torch 2.13.0+cpu` (`cuda_available=False`). `HCTTExperimentTrainer` supports `--device auto|cpu|cuda`.

## 4. Launch Command (After Human Authorization)

Preflight (authorized now, zero gradient updates):
```powershell
python Research-002/scripts/train_hctt256.py --preflight-only
```
Training (only after `TRAINING_PERMITTED = 1` and `EXECUTION_AUTHORIZED = 1`):
```powershell
python Research-002/scripts/train_hctt256.py --config Research-002/experiments/hctt256_first_training/hctt256_training_config.json
```
