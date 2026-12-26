# HOROS PROBE-1 — Phase 1 Calibration Report

**Status:** **`BLOCKED` — Real Smoke-22, Smoke-24, and Smoke-26 artifacts are missing from this clone, and Python 3.12 is not installed on this host.**  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-coupled-dynamics-telemetry`  
**Base HEAD:** `15729ea507909b6c75e516f905ba9ab2490be950`  
**Accepted Smoke-25 Controller:** `e6fe623991d75dbd87630bd0a3560fccd5a14315` (unchanged)  
**Frozen GRU SHA-256:** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (unchanged)

> **Integrity statement:** No substitute Smoke episode files were created, no raw observations were reconstructed from summary markdown, no calibration scores were fabricated, and no live Isaac Sim / Modal / training / Pilot-03 job was executed.

---

## 1. Pipeline Implementation Status (Ready Offline)

`Research-003/scripts/calibrate_coupled_franka_plant.py` has been updated with:
- Explicit CLI arguments: `--experiments-dir`, `--diag-params`, `--output-dir`, `--report-dir`, `--check-only`.
- Fail-closed preflight checker (`check_required_artifacts`) returning structured `BLOCKED` JSON and exit code `2` whenever any required artifact is missing.
- Schema validators (`validate_smoke_telemetry_payload`, `validate_diagonal_params_payload`) checking shapes, finiteness, required keys, and monotonic `step_idx`.
- Lazy `scipy.optimize.least_squares` import inside fitting code so data readers/validators remain independently testable.
- Output emitters for `dataset_manifest.json` (with SHA-256 hashes), `coupled_plant_params.json`, `coupled_loso_results.json`, `model_comparison.csv`, and SVG comparison plots.

---

## 2. Missing Required Artifacts & Exact Directory Structure

To resume calibration, restore the original read-only artifacts into the following layout (or pass `--experiments-dir <path>`):

```text
Research-003/experiments/
├── plant_calibration_smoke22_24_26/
│   └── calibrated_plant_params.json
├── phase043_modal_smoke_22_artifacts/
│   └── phase043-modal-smoke-22/
│       └── episodes/
│           ├── ep_pilot_0000_telemetry.json
│           └── ep_pilot_0000.h5
├── phase043_modal_smoke_24_artifacts/
│   └── phase043-modal-smoke-24/
│       └── episodes/
│           ├── ep_pilot_0000_telemetry.json
│           └── ep_pilot_0000.h5
└── phase043_modal_smoke_26_artifacts/
    └── phase043-modal-smoke-26/
        └── episodes/
            ├── ep_pilot_0000_telemetry.json
            └── ep_pilot_0000.h5
```

### Required Schemas
- **`ep_pilot_0000_telemetry.json`:** JSON object with non-empty `"frames"` list; each frame requires:
  - `"q_current"`: finite float list of length `7` (`rad`)
  - `"q_target"`: finite float list of length `7` (`rad`)
  - `"xy_position_error_m"`: finite float list of length `2` (`m`)
  - `"radial_alignment_error_m"`: finite float `>= 0` (`m`)
  - Optional `"step_idx"`: strictly increasing integer
- **`ep_pilot_0000.h5`:** Original read-only HDF5 episode file (hashed into `dataset_manifest.json`).
- **`calibrated_plant_params.json`:** JSON object containing length-7 finite float lists: `"kp_eff_s2"`, `"kd_eff_s1"`, `"bias_eff_rad_s2"`, `"coulomb_eff_rad_s2"`.

---

## 3. Prior Committed Results (Historical Reference Only — Not Re-Executed Here)

The existing committed report [PROBE1_EXP001_COUPLED_PLANT_CALIBRATION_REPORT.md](PROBE1_EXP001_COUPLED_PLANT_CALIBRATION_REPORT.md) documented an earlier run (not reproducible in this clone until `Research-003/experiments/` is restored):
- **Exp A (held-out Smoke-26):** `D_coupled_articulation` achieved `pos RMSE = 0.02027 rad`, `vel RMSE = 0.07789 rad/s`, `cart XY RMSE = 16.72 mm`, `final XY = 49.30 mm` (true `9.93 mm`), `sat [J0, J2, J6] = [84, 0, 140]` (true `[261, 133, 261]`).
- **Conditioning:** Full 3-run Jacobian condition number `5,252.75` (severely ill-conditioned).
- **Disclosure:** In that earlier script, `C_diagonal_calibrated` reused the 3-run `calibrated_plant_params.json` (in-sample advantage relative to held-out `D_coupled_articulation`).

---

## 4. Python 3.12 Project-Local Setup & Resume Commands

From `reproducibility/requirements-freeze.txt`, the repo pins: `numpy==1.26.4`, `scipy==1.14.1`, `h5py==3.12.1`, `pytest==8.3.3` (plus CUDA PyTorch packages for GPU training, which are **not** required for offline Phase 1 CPU checks).

```powershell
# 1. Create project-local Python 3.12 virtual environment (do not install globally)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install offline Phase 1 dependencies matching reproducibility/requirements-freeze.txt
python -m pip install --upgrade pip
pip install numpy==1.26.4 scipy==1.14.1 h5py==3.12.1 pytest==8.3.3

# 3. Run unit tests (no experiment artifacts required)
$env:PYTHONPATH = "Research-003/src"
pytest Research-003/tests/test_coupled_plant_and_telemetry.py -v

# 4. Run full Research-003 offline test suite
pytest Research-003/tests

# 5. Check real calibration artifact readiness (exits 2 with BLOCKED JSON if missing)
python Research-003/scripts/calibrate_coupled_franka_plant.py --experiments-dir Research-003/experiments --check-only

# 6. Once real Smoke-22/24/26 artifacts are restored, execute calibration & LOSO validation
python Research-003/scripts/calibrate_coupled_franka_plant.py --experiments-dir Research-003/experiments
```
