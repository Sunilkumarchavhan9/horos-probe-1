# HOROS PROBE-1 — Phase 1.3 Model C LOSO Refactor Report

**Status:** **Refactored in code; real LOSO execution `ARTIFACTS_NOT_FOUND`**  
**File:** `Research-003/scripts/calibrate_coupled_franka_plant.py`

---

## 1. Correction Implemented

Previously, Model C (`diagonal_calibrated`) reused the precomputed 3-run `calibrated_plant_params.json` inside every LOSO fold, creating an in-sample advantage over held-out Model D (`coupled_articulation`).

It now calls `fit_diagonal_baseline(tr_ds)`:
- Optimizes per-joint `[kp_j, kd_j, static_bias_j, coulomb_friction_j]` for `j = 0..6` using **only the 2 training episodes** of the active LOSO fold.
- Evaluates the exact same `CoupledFrankaPlant.rollout_open_loop()` used in held-out evaluation (no surrogate mismatch).
- Model D (`fit_coupled_j0_j2_j6(tr_ds, diag_fold_dict)`) initializes from that fold-only diagonal fit rather than any global 3-run parameter file.
- Held-out episodes are never passed to either optimizer.

---

## 2. Execution Status

- No real calibration scores were computed because the 7 required original artifact files (`ep_pilot_0000_telemetry.json`, `ep_pilot_0000.h5` for Smoke-22/24/26, and `calibrated_plant_params.json`) are not present locally.
- Calibration `--check-only` previously confirmed **`BLOCKED` (exit code `2`, `missing_count: 7`)**.
- Once the original artifacts are recovered (e.g., downloaded read-only from Modal volume `horos-probe1-sim-outputs`), run:
  ```powershell
  .\.venv\Scripts\python.exe Research-003/scripts/calibrate_coupled_franka_plant.py --experiments-dir Research-003/experiments
  ```
