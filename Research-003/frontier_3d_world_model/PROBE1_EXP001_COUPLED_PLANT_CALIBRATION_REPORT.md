# HOROS PROBE-1 — Coupled 7-DoF Plant Calibration & Comparison Report

**Branch:** `research/probe1-coupled-dynamics-telemetry`  
**Accepted Controller:** `e6fe623` (`FrankaPegInHoleController`, **unchanged**)  
**Frozen GRU SHA-256:** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (**unchanged**)  
**Status:** **NOT YET PHYSICALLY VALIDATED (Identifiability-Limited)** — Coupled SPD dynamics are implemented, deterministic, and reproduce non-zero `J0/J6` saturation, **but** the 15-parameter coupled fit is severely ill-conditioned (`cond = 5,252.75`) without `joint_efforts_nm`, raw `100 Hz` `joint_vel`, and `FRANKA_PANDA_CFG` constants.

---

## 1. Four-Model LOSO Comparison (Smoke-22, Smoke-24, Smoke-26)

*Disclosure: `C_diagonal_calibrated` uses the 3-run `calibrated_plant_params.json` baseline (in-sample advantage); `D_coupled_articulation` is strictly held-out in each LOSO fold.*

| LOSO Fold | Model | Pos RMSE (rad) | Vel RMSE (rad/s) | Cart XY RMSE (mm) | Final XY (mm) [true] | Sat `[J0, J2, J6]` [true] | J6 1s Drift (rad) | Runtime (ms) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **Exp A** (holdout `smoke26`) | `A_pd_lag` | `0.02549` | `0.06980` | `18.14` | `18.70` [`9.93`] | `[0, 0, 0]` [`261, 133, 261`] | `-0.0328` | `52.07` |
| **Exp A** (holdout `smoke26`) | `B_pd_lag_friction` | `0.02662` | `0.07111` | `18.27` | `17.67` [`9.93`] | `[0, 0, 0]` [`261, 133, 261`] | `-0.0331` | `52.41` |
| **Exp A** (holdout `smoke26`) | `C_diagonal_calibrated` *(in-sample)* | **`0.01335`** | **`0.04440`** | **`12.15`** | **`9.62`** [`9.93`] | `[0, 0, 0]` [`261, 133, 261`] | `-0.0283` | `53.40` |
| **Exp A** (holdout `smoke26`) | `D_coupled_articulation` *(held-out)* | `0.02027` | `0.07789` | `16.72` | `49.30` [`9.93`] | **`[84, 0, 140]`** [`261, 133, 261`] | `+0.0119` | `68.41` |
| **Exp B** (holdout `smoke24`) | `A_pd_lag` | `0.02621` | `0.10111` | `13.35` | `35.12` [`31.34`] | `[29, 30, 38]` [`21, 23, 0`] | `-0.1050` | `52.79` |
| **Exp B** (holdout `smoke24`) | `B_pd_lag_friction` | `0.02718` | `0.10187` | `14.09` | `34.94` [`31.34`] | `[46, 30, 71]` [`21, 23, 0`] | `-0.1015` | `55.10` |
| **Exp B** (holdout `smoke24`) | `C_diagonal_calibrated` *(in-sample)* | **`0.01291`** | **`0.05328`** | **`9.33`** | **`31.65`** [`31.34`] | `[0, 13, 0]` [`21, 23, 0`] | `-0.0841` | `52.36` |
| **Exp B** (holdout `smoke24`) | `D_coupled_articulation` *(held-out)* | `0.01986` | `0.06159` | `13.29` | `41.30` [`31.34`] | `[107, 144, 61]` [`21, 23, 0`] | `-0.0735` | `73.36` |
| **Exp C** (holdout `smoke22`) | `A_pd_lag` | `0.02407` | `0.07940` | `17.31` | `25.31` [`65.07`] | `[0, 20, 0]` [`225, 205, 139`] | `-0.0141` | `57.06` |
| **Exp C** (holdout `smoke22`) | `B_pd_lag_friction` | `0.02503` | `0.08265` | `18.63` | `22.54` [`65.07`] | `[20, 20, 0]` [`225, 205, 139`] | `-0.0049` | `52.67` |
| **Exp C** (holdout `smoke22`) | `C_diagonal_calibrated` *(in-sample)* | **`0.01377`** | **`0.05922`** | **`12.51`** | `36.69` [`65.07`] | `[0, 11, 0]` [`225, 205, 139`] | `+0.0022` | `52.21` |
| **Exp C** (holdout `smoke22`) | `D_coupled_articulation` *(held-out)* | `0.01528` | `0.06645` | `15.59` | `21.51` [`65.07`] | `[35, 2, 0]` [`225, 205, 139`] | `-0.0096` | `104.52` |

### Comparison Plots (Held-Out Smoke-26)
![Held-Out Smoke-26 J0/J2/J6](coupled_plant_j0_j2_j6_smoke26.svg)
![Held-Out Smoke-26 Cartesian](coupled_plant_cartesian_smoke26.svg)

---

## 2. Identifiability & Conditioning Audit

| Fit | Jacobian Cond # | `n_fev` | Converged | Bound-Hit Parameters |
| --- | ---: | ---: | :---: | --- |
| Full 3-run coupled fit | **`5,252.75`** | `51` | `True` | Large std err on `kp6` (`±16.54`), `cor_06` (`±3.73`), `cor_26` (`±3.14`) |
| Exp A (fit 22+24) | `2,165.85` | `35` | `True` | `c06=0.800`, `c26=0.797` (upper bounds) |
| Exp B (fit 22+26) | `1,061.80` | `26` | `True` | `cor_26=-14.99` (lower bound) |
| Exp C (fit 24+26) | `732.58` | `16` | `True` | Interior (mild coupling) |

**Conclusion:** Available telemetry is **not sufficient** to uniquely separate physical inertia coupling, Coriolis gains, stiffness, damping, armature, and friction. Missing data required:
1. Actual `FRANKA_PANDA_CFG` actuator constants and solver iteration counts.
2. Live `applied_joint_efforts_nm` / `computed_joint_efforts_nm`.
3. Raw `100 Hz` `joint_vel` (and `joint_acc` if exposed).

---

## 3. Closed-Loop Smoke-25 Replay on Coupled Plant (Controller Untouched)

| Metric | Uncalibrated `pd_lag` | Diagonal Calibrated | **Coupled 7-DoF** | Live Smoke-26 |
| --- | ---: | ---: | ---: | ---: |
| Min XY error (mm) | `0.142` | `2.319` | **`0.685`** | `9.532` |
| Final XY error (mm) | `0.727` | `12.285` | **`6.558`** | `9.930` |
| Peak XY error (mm) | `159.95` | `159.95` | `159.95` | `162.06` |
| `J0 / J2 / J6` sat steps | `16 / — / 0` | `13 / — / 0` | **`48 / 8 / 4`** | `261 / 133 / 261` |
| Fine steps (`<= 0.2925 mm`) | `2` | `0` | **`0`** | **`0`** |
| Far-field decays (`> 35 mm`) | `0` | `0` | `0` | `0` |

**Key Result:** Both calibrated plants eliminate Smoke-25's false sub-millimeter convergence (`0` fine steps). Only the coupled plant produces non-zero `J0/J2/J6` saturation simultaneously and lands at `final_xy = 6.558 mm` (close to live Smoke-26's `9.930 mm`).

---

## 4. Reproducibility & Files
- Coupled plant: `Research-003/src/probe1_3d/coupled_franka_plant.py`
- Telemetry module: `Research-003/src/probe1_3d/live_actuator_telemetry.py`
- Runner: `Research-003/scripts/calibrate_coupled_franka_plant.py`
- Params & LOSO JSON: `Research-003/experiments/coupled_plant_calibration_smoke22_24_26/`
- Run offline:
  ```powershell
  $env:PYTHONPATH="Research-003/src"
  python Research-003/scripts/calibrate_coupled_franka_plant.py
  ```
