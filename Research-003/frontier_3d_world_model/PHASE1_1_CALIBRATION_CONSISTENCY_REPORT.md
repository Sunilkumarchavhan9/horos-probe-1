# HOROS PROBE-1 — Phase 1.1 Calibration Consistency & Data Integrity Report

**Status:** **`BLOCKED`** — Real Smoke-22, Smoke-24, and Smoke-26 artifacts are missing from this clone, and Python 3.12 is not installed.

---

## 1. Surrogate Fit/Evaluation Mismatch — **FIXED**

- **Previous defect:** `calibrate_coupled_franka_plant.py::fit_coupled_j0_j2_j6` optimized a standalone 3×3 surrogate `M3` that omitted `cfg_mod = 1 + 0.05 cos(q1 - q3)`, `coulomb_friction`, and `effort_limits` clipping present in `CoupledFrankaPlant`.
- **Fix applied:** `residuals(p)` now instantiates `CoupledFrankaPlant(make_cfg(p))` and calls `.rollout_open_loop(ds["q_targ"], ds["q_curr"][0])` directly. **Fitting and held-out evaluation now execute the exact same 7-DoF implementation.**

---

## 2. Data Integrity Hardening Applied

| Check | Module | Status |
| --- | --- | --- |
| Reject `bool` as integer `step_idx` | `live_actuator_telemetry.py`, `calibrate_coupled_franka_plant.py` | **Fixed** (`isinstance(x, bool) or not isinstance(x, int)`) |
| Flag partially non-finite vectors | `live_actuator_telemetry.py` | **Fixed** (`availability[field] = "PARTIAL_NON_FINITE"` + `finite_check`) |
| Actual HDF5 internal structure validation | `calibrate_coupled_franka_plant.py::validate_hdf5_episode` | **Added** (lazy `h5py`, finiteness of numeric datasets, 1:1 or 1:5 alignment with telemetry steps) |
| Fail-closed missing-artifact check | `calibrate_coupled_franka_plant.py::check_required_artifacts` | **Active** (`BLOCKED`, exit code `2`) |
| SHA-256 provenance manifest | `calibrate_coupled_franka_plant.py` | **Active** (`dataset_manifest.json`) |

---

## 3. Remaining Calibration Separation Caveat

- Model `D_coupled_articulation` fits strictly on the 2 training episodes in each LOSO fold.
- Model `C_diagonal_calibrated` still reads the provided `calibrated_plant_params.json` (flagged via `"diag_cal_note": "uses_provided_calibrated_plant_params_json"`). When real Smoke-22/24/26 artifacts are recovered, Model C should be refit strictly per LOSO fold to eliminate any in-sample advantage.
- Physical `FRANKA_PANDA_CFG` actuator constants and `joint_efforts_nm` remain **unidentifiable** until captured live via `live_actuator_telemetry.py`.
