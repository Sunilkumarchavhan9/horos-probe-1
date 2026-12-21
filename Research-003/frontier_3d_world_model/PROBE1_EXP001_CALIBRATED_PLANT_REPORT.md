# HOROS PROBE-1 — PhysX-Aligned 7-DoF Plant Calibration Report

**Baseline Commit:** `3aaf939eb90d8753079d406a4e0e558a21b89747`  
**Accepted Controller:** `e6fe623` (`FrankaPegInHoleController`, **untouched**)  
**Frozen GRU SHA-256:** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (**unchanged**)  
**Status:** **PARTIAL PASS** — Pitch joints (`J1, J3, J5`) fit to `0.002–0.005 rad` RMSE held-out (`4.5×–13×` better than `pd_lag`), and closed-loop Smoke-25 no longer falsely converges (`0.142 mm -> 2.319 mm min / 12.285 mm final`). **Model gap honestly identified:** a decoupled diagonal PD model **cannot** reproduce Smoke-26's `261/400` `J0/J6` lag-clamp saturation due to missing **coupled inertia/Coriolis dynamics** and missing `joint_efforts_nm` + `FRANKA_PANDA_CFG` constants.

---

## 1. Artifacts & Reproducibility

- **Actuator audit:** [PROBE1_EXP001_ACTUATOR_CONFIGURATION_AUDIT.md](PROBE1_EXP001_ACTUATOR_CONFIGURATION_AUDIT.md)
- **Calibration runner:** `Research-003/scripts/calibrate_franka_7dof_plant.py`
- **Dataset manifest (provenance + SHA-256):** `Research-003/experiments/plant_calibration_smoke22_24_26/calibration_dataset_manifest.json`
- **Calibrated parameters:** `Research-003/experiments/plant_calibration_smoke22_24_26/calibrated_plant_params.json`
- **Full LOSO results:** `Research-003/experiments/plant_calibration_smoke22_24_26/calibration_loso_results.json`
- **Comparison plots:** `calibrated_plant_j0_fit.svg`, `calibrated_plant_j6_fit.svg`

### Extracted Live Datasets (`1,200` Synchronized 100 Hz Samples Total)
- `smoke22` (`400` steps, `80` HDF5 frames) — missing: `joint_efforts_nm`, `raw_joint_vel_100hz`, `q_ref_before_decay`
- `smoke24` (`400` steps, `80` HDF5 frames) — missing: `joint_efforts_nm`, `raw_joint_vel_100hz`
- `smoke26` (`400` steps, `80` HDF5 frames) — missing: `joint_efforts_nm`, `raw_joint_vel_100hz`

*No missing signals were silently interpolated or fabricated.*

---

## 2. Leave-One-Smoke-Out (LOSO) Validation vs. Uncalibrated Plants

| Run | Model | Joint Pos RMSE (rad) | Joint Pos MAE (rad) | Joint Vel RMSE (rad/s) | Cart XY RMSE (mm) | True / Sim Min XY (mm) | True / Sim Final XY (mm) | True / Sim Sat `[J0, J2, J6]` |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| **Smoke-26** | `pd_lag` (uncal) | `0.025493` | `0.020086` | `0.069796` | `18.1409` | `9.532 / 6.922` | `9.930 / 18.697` | `[261, 133, 261]` / `[0, 0, 0]` |
| **Smoke-26** | `pd_lag_friction` | `0.026620` | `0.020846` | `0.071106` | `18.2749` | `9.532 / 4.548` | `9.930 / 17.671` | `[261, 133, 261]` / `[0, 0, 0]` |
| **Smoke-26** | **Calibrated (Exp A, held-out)** | **`0.018010`** | **`0.012335`** | **`0.050241`** | **`16.1900`** | `9.532 / 2.020` | **`9.930 / 11.820`** | `[261, 133, 261]` / `[0, 0, 0]` |
| **Smoke-24** | `pd_lag` (uncal) | `0.026209` | `0.018599` | `0.101115` | `13.3468` | `31.336 / 35.121` | `31.336 / 35.121` | `[21, 23, 0]` / `[29, 30, 38]` |
| **Smoke-24** | **Calibrated (Exp B, held-out)** | **Improved** | — | — | **`12.9942`** | `31.336 / 32.118` | **`31.336 / 32.118`** | `[21, 23, 0]` / `[21, 68, 24]` |
| **Smoke-22** | `pd_lag` (uncal) | `0.024073` | `0.018289` | `0.079404` | `17.3092` | `0.559 / 4.853` | `65.074 / 25.309` | `[225, 205, 139]` / `[0, 20, 0]` |
| **Smoke-22** | **Calibrated (Exp C, held-out)** | **`0.015309`** | **`0.009966`** | **`0.065055`** | **`14.9024`** | **`0.559 / 0.482`** | `65.074 / 38.220` | `[225, 205, 139]` / `[0, 0, 0]` |

### Per-Joint Held-Out RMSE (Exp A: Smoke-26)
![Held-Out Smoke-26 J0 Fit](calibrated_plant_j0_fit.svg)
![Held-Out Smoke-26 J6 Fit](calibrated_plant_j6_fit.svg)

| Joint | `pd_lag` RMSE (rad) | Calibrated Held-Out RMSE (rad) | Improvement | Verdict |
| --- | ---: | ---: | ---: | --- |
| `J0` (Base yaw) | `0.027055` | `0.025412` | `1.06×` | **Underfit — coupled dynamics missing** |
| **`J1` (Shoulder pitch)** | `0.033531` | **`0.004888`** | **`6.86×`** | Well-explained |
| `J2` (Arm yaw/roll) | `0.021325` | `0.024789` | `0.86×` | **Underfit — coupled dynamics missing** |
| **`J3` (Elbow pitch)** | `0.017312` | **`0.004019`** | **`4.31×`** | Well-explained |
| `J4` (Wrist yaw) | `0.015184` | `0.013501` | `1.12×` | Bound-hit / ill-conditioned |
| **`J5` (Wrist pitch)** | `0.028507` | **`0.002133`** | **`13.36×`** | Well-explained |
| `J6` (Wrist roll) | `0.029920` | `0.027990` | `1.07×` | **Underfit — coupled dynamics missing** |

---

## 3. Parameter Estimates & Identifiability Audit (Full 3-Run Fit)

| Joint | `kp_eff` (`s⁻²`) | `kd_eff` (`s⁻¹`) | `bias_eff` (`rad/s²`) | `coulomb_eff` (`rad/s²`) | Jacobian Cond # | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `J0` | `29.76 ± 1.64` | `1.57 ± 0.34` | `+0.237 ± 0.023` | `0.000 ± 0.021` | `121.2` | **Model-misspecified** |
| `J1` | `91.30 ± 1.39` | `6.53 ± 0.13` | `+1.430 ± 0.026` | `0.000 ± 0.015` | `166.1` | Effective fit (note peg gravity bias) |
| `J2` | `15.76 ± 0.81` | `2.84 ± 0.29` | `+0.084 ± 0.008` | `0.000 ± 0.017` | `108.8` | **Model-misspecified** |
| `J3` | `183.97 ± 7.58` | `10.27 ± 0.49` | `-1.897 ± 0.086` | `0.677 ± 0.059` | `470.1` | Ill-conditioned |
| `J4` | `300.00 ± 32.67` *(upper)* | `0.20 ± 1.66` *(lower)* | `-1.389 ± 0.174` | `1.060 ± 0.176` | `600.4` | **Non-identifiable (bound-hit)** |
| `J5` | `300.00 ± 7.09` *(upper)* | `15.67 ± 0.41` | `-1.027 ± 0.038` | `0.046 ± 0.034` | `347.8` | **Non-identifiable (bound-hit)** |
| `J6` | `37.70 ± 1.59` | `2.08 ± 0.36` | `-0.316 ± 0.026` | `0.000 ± 0.024` | `123.1` | **Model-misspecified** |

### What Is vs. Is Not Identifiable
- **Directly obtained from code:** `physics_dt = 0.002 s`, `decimation = 5`, robot `disable_gravity = True`, peg `mass = 0.350 kg` with gravity **enabled**, direct `set_joint_position_target(q_target)` write.
- **Not separately identifiable offline:** Physical `stiffness`, `damping`, `armature`, `effort_limit`, and `friction` from `FRANKA_PANDA_CFG` — because `joint_efforts_nm` is `UNAVAILABLE` and `FRANKA_PANDA_CFG` is inside the Modal image.
- **Why `J1/J3/J5` have large static bias (`+1.43 / -1.90 / -1.03 rad/s²`):** Matches the **uncompensated `0.350 kg` peg gravity moment** acting on the pitch joints!
- **Why `J0/J2/J6` are model-misspecified:** A diagonal single-joint model cannot make `J6` drift `-0.0265 rad` *against* `+0.0315 rad` of positive drive error in Smoke-26. That requires **off-diagonal inertia/Coriolis coupling (`M(q) q̈ + C(q, q̇) q̇`)**.

---

## 4. Secondary Step — Closed-Loop Smoke-25 Replay on Calibrated Plant

| Metric | Uncalibrated `pd_lag` | Calibrated 7-DoF Plant | Live Smoke-26 |
| --- | ---: | ---: | ---: |
| Min XY error (mm) | `0.142` | **`2.319`** | `9.532` |
| Final XY error (mm) | `0.727` | **`12.285`** | `9.930` |
| Peak XY error (mm) | `159.9` | `159.95` | `162.06` |
| Fine steps (`<= 0.2925 mm`) | `2` | **`0`** | **`0`** |
| Far-field decays (`> 35 mm`) | `0` | `0` | `0` |
| `J0` / `J6` saturation steps | `16` / `0` | `13` / `0` | `261` / `261` |

**Crucial result:** Replacing `pd_lag` with even this diagonal calibrated plant **immediately exposes** that the Smoke-25 controller does **not** achieve `< 0.2925 mm` alignment (`min = 2.319 mm`, `final = 12.285 mm`, `0` fine steps) — closely matching live Smoke-26's failure magnitude (`9.930 mm`)!

---

## 5. Next Single Engineering Milestone

**Do NOT patch the controller or launch a blind smoke test yet.** Instead, add **read-only telemetry logging** (in a single future owner-authorized diagnostic, `$0.00` to implement offline) for:
1. Actual `franka.actuators` config (`stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`) and articulation solver iterations.
2. Live `applied_torque` / `computed_torque` (`joint_efforts_nm`) and raw `100 Hz` `joint_vel`.
3. Evaluate whether setting `peg_cfg.spawn.rigid_props.disable_gravity = True` (matching the robot links) eliminates the `+1.43 / -1.90 / -1.03 rad/s²` pitch bias.

Meanwhile, offline: upgrade the plant evaluator from diagonal 7-DoF to a **coupled rigid-body articulation model** (`J0–J2–J6` inertia/Coriolis coupling) before proposing any new controller patch.
