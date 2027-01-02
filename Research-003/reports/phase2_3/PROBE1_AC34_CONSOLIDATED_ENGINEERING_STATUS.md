# HOROS PROBE-1 — AC.34 Consolidated Engineering Status

**Date:** 2027-01-02  
**Repository / Branch / HEAD:** `Sunilkumarchavhan9/horos-probe-1` / `research/probe1-p23-live-isaac-qualification` / `03f726194a9dbdbc606efef643f758d95ce4ac9c`  
**Final Status:** **`READY_FOR_OWNER_AUTHORIZATION`** *(NOT `READY_TO_EXECUTE`)*  
**Execution Controls:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`

## Subsystem Status Matrix
| Subsystem | Classification | Evidence |
|---|---|---|
| Simulator execution (Isaac Sim 5.1.0, L40S) | `VERIFIED_LIVE` | AC.27 (`task-3652`, 200 steps) & AC.31 (`task-3837`, 260 steps / 1,300 substeps) |
| Forward kinematics vs simulator | `VERIFIED_LIVE` | AC.31: mean `0.000000 m`, max `0.000001 m` (1 µm) |
| Controller architecture (AC.32S) | `VERIFIED_OFFLINE` | Isolated timestep-invariant controller; `D1`–`D3` enforced |
| Contact geometry (`z = 0.035 m` rim) | `VERIFIED_LIVE` | AC.27 & AC.31 scene integrity (`pos_err = 9.10e-8 m`, `hole_center_discrepancy = 0.0 m`) |
| Descent velocity control | `VERIFIED_OFFLINE` | Timestep-invariant across 50/100/200/500 Hz; unapproved numerical values (`null`) |
| Timestep invariance | `VERIFIED_OFFLINE` | `test_phase23ac32s_timestep_invariant.py` |
| Force telemetry capture (`500 Hz`, 4 filters) | `PARTIALLY_VERIFIED` | Live no-contact capture verified (`1,300/1,300`); **under-load** response untested |
| Contact detection | `NOT_VERIFIED` | `0/1,300` nonzero samples in AC.31 due to `approach_hover_clearance_m = 0.040 m` |
| Orientation validation (`AC33R-D3`) | `VERIFIED_OFFLINE` | In-controller `validate_peg_quat_wxyz_downward()` + harness defense-in-depth |
| Full-rate `500 Hz` force validation (`AC33R-D2`) | `VERIFIED_OFFLINE` | Mandatory `expected_substeps_per_control` + `substep_force_norms_n`; zero 100 Hz fallback |
| Artifact integrity (SHA-256) | `VERIFIED_LIVE` | AC.31: `1,462,969 B` raw; both checksums independently verified |
| RPC transport (`modal_rpc_zlib_b64_v1`) | `VERIFIED_LIVE` | AC.31: `204,821 B` compressed, bypassed `20,000 B` stdout cap |
| Lifecycle & shutdown (`AC33R-D4`) | `BLOCKING` | Offline lock/idempotency/ownership fixes verified (`AC.33R2`); **live `sim_app.close()` 15.007 s hang unresolved** |
| Regression coverage | `VERIFIED_OFFLINE` | Focused AC.32–AC.33R2: `56 passed in 2.34s`; full suite recorded in `PROBE1_AC34_REGRESSION_REPORT.md` |
