# HOROS PROBE-1 — Phase 1.4 Diagonal Calibration Report

**Status:** **`CALIBRATION_COMPLETED_WITH_IDENTIFIABILITY_LIMITATIONS`**  
**Script:** `Research-003/scripts/calibrate_franka_7dof_plant.py`  
**Command:** `.\.venv\Scripts\python.exe Research-003/scripts/calibrate_franka_7dof_plant.py` (`EXIT=0`, `26 s`)  
**Output:** `Research-003/experiments/plant_calibration_smoke22_24_26/calibrated_plant_params.json`  
**Output SHA-256:** `9d99cd7072f619870d10f5d400c46bfff5c471e53958f150c5231a7b06668f2c`  
**Training Data:** Real recovered Smoke-22, Smoke-24, Smoke-26 (`9/9` SHA-256 verified against historical references; `400` 100 Hz steps / `80` 20 Hz HDF5 frames each).

---

## 1. Full 3-Run Effective Parameter Estimates (`calibrated_plant_params.json`)

| Joint | `kp_eff_s2` | `kd_eff_s1` | `bias_eff_rad_s2` | `coulomb_eff_rad_s2` | Jacobian Cond # | Bound / Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `J0` | `29.7569 ± 1.6359` | `1.5698 ± 0.3354` | `+0.2372 ± 0.0235` | `0.0000 ± 0.0207` | `121.20` | Interior (`coul=0` lower bound) |
| `J1` | `91.3031 ± 1.3906` | `6.5345 ± 0.1266` | `+1.4297 ± 0.0261` | `0.0000 ± 0.0151` | `166.07` | Effective fit (pitch gravity bias) |
| `J2` | `15.7640 ± 0.8116` | `2.8379 ± 0.2940` | `+0.0840 ± 0.0085` | `0.0000 ± 0.0174` | `108.82` | Interior (`coul=0` lower bound) |
| `J3` | `183.9707 ± 7.5761` | `10.2685 ± 0.4853` | `-1.8972 ± 0.0861` | `0.6768 ± 0.0588` | `470.06` | Ill-conditioned |
| `J4` | **`299.9991 ± 32.6684`** | **`0.2000 ± 1.6607`** | `-1.3888 ± 0.1738` | `1.0600 ± 0.1757` | `600.41` | **BOUND-HIT (`kp≈300`, `kd=0.2`)** |
| `J5` | **`300.0000 ± 7.0856`** | `15.6692 ± 0.4110` | `-1.0267 ± 0.0376` | `0.0460 ± 0.0336` | `347.76` | **BOUND-HIT (`kp=300`)** |
| `J6` | `37.7005 ± 1.5914` | `2.0845 ± 0.3604` | `-0.3164 ± 0.0260` | `0.0000 ± 0.0236` | `123.07` | Interior (`coul=0` lower bound) |

*Note: All parameters are **effective acceleration-level ratios** (not physical `N·m/rad` constants), because `joint_efforts_nm` and `FRANKA_PANDA_CFG` are unavailable.*
