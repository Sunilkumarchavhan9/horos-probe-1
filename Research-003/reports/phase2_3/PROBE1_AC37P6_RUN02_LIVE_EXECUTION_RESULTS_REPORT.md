# HOROS PROBE-1 — AC.37P6 Run 02 Live Four-Wall Execution Results Report

**Date:** 2027-01-02  
**Run ID:** `phase23ac37p6-four-wall-sensor-02`  
**Modal App ID:** `ap-niNCOE3vfrLPSovaDzPNvq` (`horos-probe1-ac37p6-four-wall-02`)  
**Image / Stack:** `im-wL9XuJayzChwRHFFcTmd43`, `NVIDIA L40S` (`46068 MiB`), Driver `620.70.10`, Isaac Sim **`5.1.0.0`**, Isaac Lab **`v2.3.2` / `0.54.2`** (`37ddf626871758333d6ed89cf64ad702aef127d0`)  
**Final Verdict:** **`FOUR_WALL_SENSOR_QUALIFICATION_PASSED`** *(with documented timeout-interrupted shutdown note)*

## 1. Live Four-Wall Attribution (`[1, 1, 4, 3]`, `500 Hz`, exact `Δt = 2,000,000 ns`)
All 4 wall prims resolved `valid: true` under `/World/envs/env_0/HoleFixture/...`. Both `force_matrix_w` and `friction_forces_w` reported shape **`[1, 1, 4, 3]`** across all `8` cases (`640` physics substeps, `all_dts_exact_500hz = true`, `timestamps_strictly_monotonic = true`).

| Case (Steps) | Applied Force | `wall_pos_x` (0) Normal | `wall_neg_x` (1) Normal | `wall_pos_y` (2) Normal | `wall_neg_y` (3) Normal | Result |
|---|---|---|---|---|---|---|
| `case_00_no_contact` (30) | `[0, 0, 0]` N | `0.0` | `0.0` | `0.0` | `0.0` | **PASS** |
| `case_01_wall_pos_x` (100) | `[+10, 0, 0]` N | **`[-9.99979, 0, 0]`** | `0.0` | `0.0` | `0.0` | **PASS (`0.0021%`)** |
| `case_02_wall_neg_x` (100) | `[-10, 0, 0]` N | `0.0` | **`[+9.99979, 0, 0]`** | `0.0` | `0.0` | **PASS (`0.0021%`)** |
| `case_03_wall_pos_y` (100) | `[0, +10, 0]` N | `0.0` | `0.0` | **`[0, -9.99979, 0]`** | `0.0` | **PASS (`0.0021%`)** |
| `case_04_wall_neg_y` (100) | `[0, -10, 0]` N | `0.0` | `0.0` | `0.0` | **`[0, +9.99979, 0]`** | **PASS (`0.0021%`)** |
| `case_07_separation` (30) | `[0, 0, 0]` N | `0.0` | `0.0` | `0.0` | `0.0` | **PASS** |

## 2. Simultaneous Multi-Wall Equilibrium (Normal + Friction Resultant)
- **`case_05_tangential_friction_pos_x`** (applied **`[+10.0, +15.0, 0.0] N`**):
  - `wall_pos_x`: normal `[-9.61169, 0, 0]`, friction `[0, -3.38872, -1.17038]`
  - `wall_pos_y`: normal `[0, -11.61131, 0]`, friction `[-0.38834, 0, +1.17034]`
  - **Net resultant:** **`[-10.00003, -15.00003, -0.00004] N`** (**`0.0003%` error!**)
- **`case_06_corner_pos_x_pos_y`** (applied **`[+10.0, +10.0, 0.0] N`**):
  - `wall_pos_x`: normal `[-6.11196, 0, 0]`, friction `[0, -0.66424, -0.77427]`
  - `wall_pos_y`: normal `[0, -9.33578, 0]`, friction `[-3.88806, 0, +0.77422]`
  - **Net resultant:** **`[-10.00002, -10.00002, -0.00005] N`** (**`0.0002%` error!**)

## 3. Artifact Integrity, Spend, Cleanup & Shutdown
- **Pre-shutdown artifact:** `7,993 B`, **`artifact_sha256_verified = true`**, `payload_sha256 = f3d747e2080be8159a2af748d9f7240ab3ffa0526f6b9c515d34b81a182a85ea`.
- **Wall duration / Est. cost:** `28.416 s` (`13.021 s` before close) → **`~$0.0182 USD`** *(well under `$0.1917` worst-case & `$1.00` guard; invoice authoritative)*.
- **Shutdown status (honest):** **Timeout-interrupted exit (`returncode = 0`)** — `15.0 s` `SIGALRM` fired inside `_app_control_on_stop_handle_fn() -> omni.timeline.get_timeline_interface().is_playing()`.
- **Container cleanup:** **`0` active containers**, app **`ap-niNCOE3vfrLPSovaDzPNvq`** **`stopped`**, `Tasks: 0`.
- **Scope preserved:** `franka_loaded=false`, `peg_insertion_executed=false`, `training_occurred=false`, `persistence_occurred=false`, `checkpoint_created=false`, `retries=0`. **AC.38 NOT started.** Authorization **expired**.
