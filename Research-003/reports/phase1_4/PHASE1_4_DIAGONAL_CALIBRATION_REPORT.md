# HOROS PROBE-1 — Phase 1.4 Diagonal Calibration Report (Isolated Run)

**Verdict:** **`CALIBRATION_COMPLETED_WITH_IDENTIFIABILITY_LIMITATIONS`**  
**Commit:** `229b7b616e3329c055ea7f819b3e2f7f85602304` (`research/probe1-coupled-dynamics-telemetry`)  
**Runtime:** Python `3.12.10`, `numpy==1.26.4`, `scipy==1.14.1`, `h5py==3.12.1`, `pytest==8.3.3`  
**Script:** `Research-003/scripts/calibrate_franka_7dof_plant.py` (`EXIT=0`)  
**Output Dir:** `Research-003/experiments/phase1_4_diagonal_calibration/`  
**Plot Dir:** `Research-003/reports/phase1_4/diagonal/` (`calibrated_plant_j0_fit.svg`, `calibrated_plant_j6_fit.svg` — historical plots in `frontier_3d_world_model/` **untouched**)

## 1. Output SHA-256 Hashes

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `calibrated_plant_params.json` | `1,183` | `9d99cd7072f619870d10f5d400c46bfff5c471e53958f150c5231a7b06668f2c` |
| `calibration_dataset_manifest.json` | `1,841` | `00c54f18cd34793418df515773cb0706b78400a528dc70a4a6440d41ded41cad` |
| `calibration_loso_results.json` | `15,547` | `dcc10d035d3c14b306373f6c37652e159e5177f58679d52e583a8430f4cc0efc` |

## 2. Parameter Validation (`7` finite values per array)

| Joint | `kp_eff_s2` | `kd_eff_s1` | `bias_eff_rad_s2` | `coulomb_eff_rad_s2` | Cond # | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `J0` | `29.7569 ± 1.6359` | `1.5698 ± 0.3354` | `+0.2372 ± 0.0235` | `0.0000 ± 0.0207` | `121.20` | `coul=0` lower bound |
| `J1` | `91.3031 ± 1.3906` | `6.5345 ± 0.1266` | `+1.4297 ± 0.0261` | `0.0000 ± 0.0151` | `166.07` | Effective pitch fit |
| `J2` | `15.7640 ± 0.8116` | `2.8379 ± 0.2940` | `+0.0840 ± 0.0085` | `0.0000 ± 0.0174` | `108.82` | `coul=0` lower bound |
| `J3` | `183.9707 ± 7.5761` | `10.2685 ± 0.4853` | `-1.8972 ± 0.0861` | `0.6768 ± 0.0588` | `470.06` | Ill-conditioned |
| `J4` | **`299.9991 ± 32.6684`** | **`0.2000 ± 1.6607`** | `-1.3888 ± 0.1738` | `1.0600 ± 0.1757` | `600.41` | **BOUND-HIT (`kp≈300, kd=0.2`)** |
| `J5` | **`300.0000 ± 7.0856`** | `15.6692 ± 0.4110` | `-1.0267 ± 0.0376` | `0.0460 ± 0.0336` | `347.76` | **BOUND-HIT (`kp=300`)** |
| `J6` | `37.7005 ± 1.5914` | `2.0845 ± 0.3604` | `-0.3164 ± 0.0260` | `0.0000 ± 0.0236` | `123.07` | `coul=0` lower bound |
