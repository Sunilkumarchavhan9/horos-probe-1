# HOROS PROBE-1 — Phase 1.4 Coupled Calibration Report

**Status:** **`CALIBRATION_COMPLETED_WITH_IDENTIFIABILITY_LIMITATIONS`**  
**Script:** `Research-003/scripts/calibrate_coupled_franka_plant.py`  
**Command:** `.\.venv\Scripts\python.exe Research-003/scripts/calibrate_coupled_franka_plant.py --experiments-dir Research-003/experiments --diag-params Research-003/experiments/plant_calibration_smoke22_24_26/calibrated_plant_params.json --output-dir Research-003/experiments/phase14_coupled_calibration --report-dir Research-003/frontier_3d_world_model/phase14_plots` (`EXIT=0`, `15 s`)  
**Preflight `--check-only`:** `status: "READY"` (`EXIT=0`, `3/3` datasets verified including HDF5 structure and SHA-256).

---

## 1. Optimization & Provenance Outputs

- `Research-003/experiments/phase14_coupled_calibration/dataset_manifest.json`
- `Research-003/experiments/phase14_coupled_calibration/coupled_plant_params.json`
- `Research-003/experiments/phase14_coupled_calibration/coupled_loso_results.json`
- `Research-003/experiments/phase14_coupled_calibration/model_comparison.csv`
- Plots: `Research-003/frontier_3d_world_model/phase14_plots/coupled_plant_j0_j2_j6_smoke26.svg`, `coupled_plant_cartesian_smoke26.svg`

### Full 3-Run Coupled Fit (`coupled_plant_params.json`)
- Converged: `True` (`n_fev = 46`), **Jacobian condition number: `5,306.45` (severely ill-conditioned)**.
- Coupling weights: `c02 = -0.1461 ± 0.0547`, `c06 = -0.0003 ± 0.0959`, `c26 = -0.1597 ± 0.0605`.
- Effective Coriolis gains: `cor_06 = +14.9738 ± 3.7804` *(near `+15` bound)*, **`cor_26 = -15.0000 ± 3.1645` *(bound-hit)***, `cor_60 = +5.4946 ± 1.0013`.
- Refitted `J0/J2/J6` PD: `kp = [5.9688, 24.2817, 79.3886]`, `kd = [4.6724, 3.6475, 10.3101]`, `bias = [+0.0545, +0.1388, -0.5151]`.
- Closed-loop Smoke-25 replay (controller untouched): `min_xy = 0.108 mm`, `final_xy = 5.925 mm`, `peak_xy = 159.95 mm`, `sat [J0, J2, J6] = [51, 8, 4]`, `far_field_decays = 0`, `fine_steps_below_0_2925mm = 1`.
