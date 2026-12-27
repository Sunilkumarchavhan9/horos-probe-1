# HOROS PROBE-1 — Phase 2.0 First Episode Report

**Episode Status:** **`EXECUTION_NOT_AUTHORIZED`** / **`REMOTE_GPU_REQUIRED`**  
**Data Collected:** **`False`** (no live episode executed; no synthetic data labeled as collected)  
**Training Occurred:** **`False`** (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`)

- **Target episode verified in manifest:** `p16_nominal_approach_00` (`horizon_steps=400`, `100 Hz` control, `20 Hz` obs, `500 Hz` physics).
- **Manifest SHA-256 independently verified:** `e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1`.
- **Live gate verified fail-closed:** `python -m probe1_world_model.phase20_sim_runner --run-live` exits `2` with `EXECUTION_NOT_AUTHORIZED`.
