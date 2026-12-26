# HOROS PROBE-1 — Phase 1.2 Execution Validation Report

**Status:** **`OFFLINE_TESTS_PASSED`** *(real calibration remains `BLOCKED_ON_REAL_EXPERIMENT_DATA` and live physical fidelity remains `BLOCKED_ON_PHYSICAL_PARAMETERS`)*  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-coupled-dynamics-telemetry`  
**HEAD:** `15729ea507909b6c75e516f905ba9ab2490be950` (uncommitted, no push)  
**Runtime:** Python `3.12.10` in `.venv` (`numpy==1.26.4`, `scipy==1.14.1`, `h5py==3.12.1`, `pytest==8.3.3`)

---

## 1. Executed Validation Results (`validate_phase1.ps1`)

Command:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Research-003\scripts\validate_phase1.ps1
```

| Step | Result | Exact Summary | Exit Code |
| --- | --- | --- | ---: |
| Rigid-body dynamics tests (`test_franka_rigid_body_dynamics.py`) | **`PASSED`** | `8 passed in 13.14s` | `0` |
| Coupled plant & telemetry tests (`test_coupled_plant_and_telemetry.py`) | **`PASSED`** | `11 passed in 5.95s` | `0` |
| Full Research-003 test suite (`Research-003/tests`) | **`PASSED`** | `367 passed, 13 skipped in 20.08s` | `0` |
| Calibration `--check-only` (`calibrate_coupled_franka_plant.py`) | **`BLOCKED`** | `present_count: 0`, `missing_count: 7` | `2` |

*(The 13 skipped tests in the full suite are optional/missing-runtime or artifact-gated tests; 0 failed.)*

---

## 2. Verified Numerical Properties (`test_franka_rigid_body_dynamics.py`)

All 8 Lagrangian mechanics tests passed on randomized valid Franka configurations:
- `M(q)` symmetric positive definite across 20 random configs
- `Ṁ - 2C` skew-symmetry (`atol=1e-6`) across 10 random configs
- Gravity torque matches finite-difference gradient of potential energy `∇_q U(q)` (`rtol=1e-5`) across 10 random configs
- Gravity compensation equilibrium (`q̈ = 0` at `dq = 0`, `atol=1e-10`) across 8 random configs
- Total energy `T + U` conservation under RK4 over 100 substeps (`rtol=1e-5`)
- Independent `robot_disable_gravity` and `peg_disable_gravity` toggles
- Deterministic RK4 rollout, effort saturation, velocity limits, and joint limits
- Non-finite (`NaN`/`Inf`) input rejection

---

## 3. Remaining Blockers

1. **Real experiment data missing (`BLOCKED_ON_REAL_EXPERIMENT_DATA`):** 7 files missing under `Research-003/experiments/` (`ep_pilot_0000_telemetry.json` and `ep_pilot_0000.h5` for Smoke-22/24/26, plus `calibrated_plant_params.json`).
2. **Physical simulator parameters unresolved (`BLOCKED_ON_PHYSICAL_PARAMETERS`):** `panda_hand` mass/inertia, live Isaac Lab v2.3.2 `FRANKA_PANDA_CFG` (`stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`), PhysX solver iterations, and physical joint friction.
