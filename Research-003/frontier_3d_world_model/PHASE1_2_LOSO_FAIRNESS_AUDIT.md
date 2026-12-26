# HOROS PROBE-1 — Phase 1.2 LOSO Fairness Audit

**Status:** **Infrastructure fixed; execution `BLOCKED_ON_REAL_EXPERIMENT_DATA`** (original Smoke-22/24/26 artifacts not found locally).

---

## 1. Per-Model Separation After Fix (`calibrate_coupled_franka_plant.py`)

| Model | Training Data Used Per Fold | Strict LOSO Separation? |
| --- | --- | --- |
| **A: `pd_lag`** | None (fixed baseline) | **Yes** |
| **B: `pd_lag_friction`** | None (fixed baseline) | **Yes** |
| **C: `diagonal_calibrated`** | **2 fold training runs only** (`fit_diagonal_baseline(tr_ds)`) | **Yes (FIXED)** |
| **D: `coupled_articulation`** | **2 fold training runs only** (`fit_coupled_j0_j2_j6(tr_ds, diag_fold_dict)`) | **Yes** |

Previously, Model C read the 3-run `calibrated_plant_params.json` directly inside each fold. Now `fit_diagonal_baseline()` optimizes per-joint `[kp, kd, static_bias, coulomb_friction]` strictly on the 2 training runs of each fold using `CoupledFrankaPlant.rollout_open_loop()`, and Model D initializes from that fold-only diagonal fit. Zero held-out episode leakage remains.

---

## 2. Missing Local Experiment Artifacts

Searched `horos-probe-1`, `Downloads`, and `Desktop`: none of the following raw files exist locally:
- `phase043_modal_smoke_22_artifacts/phase043-modal-smoke-22/episodes/ep_pilot_0000_telemetry.json`
- `phase043_modal_smoke_22_artifacts/phase043-modal-smoke-22/episodes/ep_pilot_0000.h5`
- `phase043_modal_smoke_24_artifacts/phase043-modal-smoke-24/episodes/ep_pilot_0000_telemetry.json`
- `phase043_modal_smoke_24_artifacts/phase043-modal-smoke-24/episodes/ep_pilot_0000.h5`
- `phase043_modal_smoke_26_artifacts/phase043-modal-smoke-26/episodes/ep_pilot_0000_telemetry.json`
- `phase043_modal_smoke_26_artifacts/phase043-modal-smoke-26/episodes/ep_pilot_0000.h5`
- `plant_calibration_smoke22_24_26/calibrated_plant_params.json`
