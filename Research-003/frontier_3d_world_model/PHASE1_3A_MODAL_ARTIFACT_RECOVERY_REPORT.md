# HOROS PROBE-1 — Phase 1.3A Modal Artifact Recovery Report

**Status:** **`PARTIALLY_RECOVERED` — 9/9 original Smoke-22/24/26 files RECOVERED & SHA-256 VERIFIED**; only derived offline file `calibrated_plant_params.json` is not on the Modal volume (`MISSING`).  
**Modal CLI Version:** `1.7.1` (isolated `$HOME\modal-tools\Scripts\modal.exe`; research `.venv` untouched)  
**Modal Authentication:** **Authenticated** — workspace/profile `sunilkumarchavhan9` (official browser flow, zero credentials shared)  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-coupled-dynamics-telemetry`  
**HEAD:** `15729ea507909b6c75e516f905ba9ab2490be950` (uncommitted, no push)

---

## 1. Modal Volume Discovery (Read-Only)

- `modal volume list --json`:
  - `horos-probe1-kit-cache` (`created_by: sunilkumarchavhan9`)
  - **`horos-probe1-sim-outputs`** (`created_by: sunilkumarchavhan9`)
- Root listing (`/`): `smoke_test_reports/`, `datasets/`.
- Target directories confirmed under `/datasets/`:
  - `datasets/phase043-modal-smoke-22`
  - `datasets/phase043-modal-smoke-24`
  - `datasets/phase043-modal-smoke-26`

---

## 2. Artifact Recovery & SHA-256 Verification Table

Downloaded read-only via `modal volume get` to staging directory `$HOME\Documents\HOROS_MODAL_RECOVERY\smoke{22,24,26}` (`EXIT=0`), then copied byte-for-byte into `Research-003/experiments/phase043_modal_smoke_{22,24,26}_artifacts/phase043-modal-smoke-{22,24,26}/`.

| Run | Remote Path on `horos-probe1-sim-outputs` | Size (bytes) | SHA-256 Verified | Match | Status |
| --- | --- | ---: | --- | :---: | :---: |
| Smoke-22 | `datasets/phase043-modal-smoke-22/collection_manifest.json` | `6,991` | `ba9de85673207cecc95230134d839567dd5c10bd03e322988fe6fe4abe281a99` | **`True`** | **`FOUND`** |
| Smoke-22 | `datasets/phase043-modal-smoke-22/episodes/ep_pilot_0000.h5` | `78,051` | `334f78f023ce7ded82de1343aada6494f70d7888fe1376002c924a2e1ad0f05d` | **`True`** | **`FOUND`** |
| Smoke-22 | `datasets/phase043-modal-smoke-22/episodes/ep_pilot_0000_telemetry.json` | `750,886` | `d306a0f84aa980bc648b604fb428d74f39c03ee95da0ab56f33a7142eabdbf60` | **`True`** | **`FOUND`** |
| Smoke-24 | `datasets/phase043-modal-smoke-24/collection_manifest.json` | `7,541` | `6203c8ad80213656fcb22e6a47ccfa5a8505a551aac3a93e69608dc75c73f360` | **`True`** | **`FOUND`** |
| Smoke-24 | `datasets/phase043-modal-smoke-24/episodes/ep_pilot_0000.h5` | `78,292` | `bd2cae916424286218026c905e5ab79cc6cc5bec780f57969db5614aa14714fc` | **`True`** | **`FOUND`** |
| Smoke-24 | `datasets/phase043-modal-smoke-24/episodes/ep_pilot_0000_telemetry.json` | `931,128` | `762c2ed600c003dda43004602521b426e2b8cbc59cff124c2f5d91b00c7ba33e` | **`True`** | **`FOUND`** |
| Smoke-26 | `datasets/phase043-modal-smoke-26/collection_manifest.json` | `7,445` | `eeed3f74f117002ef9adc26896ea00e5df50048aa9772f30c8ce9e20434010c8` | **`True`** | **`FOUND`** |
| Smoke-26 | `datasets/phase043-modal-smoke-26/episodes/ep_pilot_0000.h5` | `78,060` | `769bcdd2e9981d7ef497bf89ca2470298585a2366f765b1559ebf099c38cf203` | **`True`** | **`FOUND`** |
| Smoke-26 | `datasets/phase043-modal-smoke-26/episodes/ep_pilot_0000_telemetry.json` | `933,603` | `0d4c0248a541028f3285d4e07947f54a4ea1beca5cc355f09e58240de5f97983` | **`True`** | **`FOUND`** |
| Calibration | `calibrated_plant_params.json` | — | — | — | **`MISSING`** *(derived offline file, not stored on Modal volume)* |

---

## 3. JSON Telemetry & HDF5 Dataset Inspection

For **all three runs** (Smoke-22, Smoke-24, Smoke-26):
- **Telemetry JSON:** `400` frames (`100 Hz`), top keys `['episode_id', 'frames', 'num_control_steps', 'telemetry_source']`.
  - `q_current`: `(400, 7)`, `finite=True`
  - `q_target`: `(400, 7)`, `finite=True`
  - `xy_position_error_m`: `(400, 2)`, `finite=True`
  - `radial_alignment_error_m`: `(400,)`, `finite=True`
- **HDF5 (`ep_pilot_0000.h5`):** `15` datasets, `80` frames (`20 Hz`), **all numeric datasets `finite=True`**.
  - Exact **1:5 observation-to-control alignment** (`80 × 5 = 400`).
  - Observables: `action_values (80,7)`, `control_subactions (80,5,7)`, `ee_pos_m (80,3)`, `ee_quat_wxyz (80,4)`, `ee_vel_m_s (80,3)`, `joint_positions_rad (80,7)`, `joint_velocities_rad_s (80,7)`, `timestamps_s (80,)`.
  - Privileged targets: `contact_events (80,)`, `contact_net_force_n (80,3)`, `obj_ang_vel_rad_s (80,3)`, `obj_lin_vel_m_s (80,3)`, `obj_pos_m (80,3)`, `obj_quat_wxyz (80,4)`, `operational_mode (80,)`.

---

## 4. Calibration `--check-only` Result

```text
Command: .\.venv\Scripts\python.exe Research-003/scripts/calibrate_coupled_franka_plant.py --experiments-dir Research-003/experiments --check-only
Status: BLOCKED (EXIT=2)
present_count: 6 / 7 (all 3 Smoke telemetry JSON + HDF5 pairs present)
missing_count: 1 (Research-003\experiments\plant_calibration_smoke22_24_26\calibrated_plant_params.json)
```

---

## 5. Remaining Physical Parameter Gaps & Next Steps

1. **Regenerate `calibrated_plant_params.json` offline** (optional — only needed for the legacy global-baseline check, since Model C is now refit strictly per LOSO fold in `calibrate_coupled_franka_plant.py`):
   ```powershell
   $env:PYTHONPATH = "Research-003/src"
   .\.venv\Scripts\python.exe Research-003/scripts/calibrate_franka_7dof_plant.py
   ```
2. **Run strict per-fold LOSO calibration** with the newly recovered real Smoke-22/24/26 artifacts:
   ```powershell
   $env:PYTHONPATH = "Research-003/src"
   .\.venv\Scripts\python.exe Research-003/scripts/calibrate_coupled_franka_plant.py --experiments-dir Research-003/experiments
   ```
3. **Physical parameters still requiring live Isaac Lab v2.3.2 capture:** `FRANKA_PANDA_CFG` (`stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`), `panda_hand` USD mass/CoM/inertia, PhysX solver iteration counts, and live `applied_torque`/`computed_torque` (`joint_efforts_nm`).
