# HOROS PROBE-1 — P63.4.1 HCTT-256 Benchmark Readiness

**Model:** `HCTTWorldModel` (`Research-002/src/world_model_vnext/hctt.py`)  
**Evaluator:** `HCTTReadOnlyEvaluator` (`Research-002/src/world_model_vnext/evaluator.py`)  
**Governance State:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

## 1. HCTT-256 Evaluation Readiness Table

| Metric / Capability | Can Compute Now? | Requirement / Blocker | Notes |
|---|---|---|---|
| Dataset schema, windowing, split disjointness, quarantine checks | **Yes (Now)** | None (`HCTTTemporalDataset` + `AuditTargetLoader`) | Read-only qualification verified |
| Frozen baseline comparison (`B1`–`B4` on legacy splits) | **Yes (Now)** | `Research-002/checkpoints/phase3_4/` (37 files) | Legacy baselines only; not HCTT-256 |
| Multi-horizon state/wrench MSE & RMSE (`H in {1,3,5,10,20}`) | **Blocked** | Requires **trained `HCTTWorldModel` weights** (`TRAINING_PERMITTED = 1`) | Untrained random weights give non-scientific numbers |
| Contact-mode `macro_f1_all_5`, per-class F1, ECE, Brier | **Blocked** | Requires **trained weights** + evaluator `LCB95` cluster bootstrap | `HCTTReadOnlyEvaluator` currently computes pooled point estimates only |
| Latent friction ($\mu$) and mass ($m$) $R^2$, Pearson $r$, Spearman $\rho$ | **Blocked** | Requires **trained weights** (+ `D-03` mass conditioning sign-off) | |
| Conformal coverage (`>= 90%` at `1 - alpha = 0.90`) | **Blocked** | Requires **trained weights + `calib` split calibration** (`N_calib >= 60`) | Split-conformal quantiles depend on trained model residuals |
| Final blind benchmark & OOD gate passage ($\text{LCB}_{95\%}$) | **Blocked** | Requires **trained weights + new private blind holdout** (`N = 240`, Ed25519 signed) | Stage 3.5 `final_holdout/` is permanently quarantined |

## 2. Claims Not Supported by Single-Gripper Simulation

- **No full humanoid validation:** `stage3_production/` and `prelift_long/` model single-gripper `compliant_prelift` and `peg_in_hole` in pure-Python CPU simulation only.
- **No sim-to-real transfer claim:** Zero Isaac Sim, PhysX 5, TacSL, RGB-D, or physical robot trials exist in the workspace.
- **No variable-contact (`N in {3,4,5}`) claim:** `HCTT-256` operates on fixed `23D/5D` and `15D/6D` schemas.
