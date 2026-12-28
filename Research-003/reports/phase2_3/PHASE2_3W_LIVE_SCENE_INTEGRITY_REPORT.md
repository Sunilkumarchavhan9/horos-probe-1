# HOROS PROBE-1 — Phase 2.3W Live Scene-Integrity Report

**Date:** 2026-12-28  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Verbatim JSON evidence:** [`phase23w_scene_integrity_01_live_report.json`](phase23w_scene_integrity_01_live_report.json) (`4,915` bytes)

## 1. Execution Identifiers & Runtime
| Field | Value |
|---|---|
| Job ID | `phase23w-scene-integrity-01` |
| Job kind | `phase23w_scene_integrity_smoke_test` |
| Function call ID | `fc-01MAYYJTMTYNV4SGWV28E84NYM` |
| Hardware / Driver | `NVIDIA L40S` (`45508 MiB`), Driver `620.70.10`, CUDA `true`, Vulkan ICD `true` |
| Kernel | `4.19.0-gvisor` (Ubuntu 22.04.5) |
| Subprocess status | **`SCENE_INTEGRITY_QUALIFIED_WITH_FORCED_EXIT`** (`failure_error: null`) |
| Duration | `56s` wall-clock (`9.423s` scene/init/step + `15.008s` shutdown timeout inside container) |
| Isolation | `controller_invocation_count: 0`, `physics_substeps_executed: 5`, `live_episode_collected: false`, `persistent_volume_written: false`, `training_occurred: false` |

## 2. All Six Scene-Integrity Verdicts
| Verdict | Live Result |
|---|---|
| `FRANKA_SCENE_READY` | **`true`** |
| `PEG_HAND_ATTACHMENT_VERIFIED` | **`true`** |
| `HOLE_GEOMETRY_CONSISTENT` | **`true`** |
| `PEG_TIP_GEOMETRY_VERIFIED` | **`true`** |
| `INITIAL_STATE_CONTRACT_VERIFIED` | **`true`** |
| `SCENE_INTEGRITY_VERIFIED` | **`true`** |

## 3. Pre-Step vs. Post-Step Measurements
| Measurement | Pre-Step | Post-Step (after 5 PhysX substeps) |
|---|---|---|
| Attachment joint | `/World/envs/env_0/PegHandFixedJoint` | `/World/envs/env_0/PegHandFixedJoint` |
| `pos_err_m` | `8.88e-10 m` | `9.02e-8 m` (tolerance `0.002 m`) |
| `rot_err_rad` | `0.0` | `0.0` (tolerance `0.02 rad`) |
| `hand_world_pos_m` | `[0.339427, -0.0, 0.362796]` | `[0.340125, -0.000062, 0.363771]` |
| `peg_root_world_pos_m` | `[0.339427, -0.0, 0.229396]` | `[0.337669, -0.000824, 0.230396]` |
| `peg_tip_world_pos_m` | `[0.339427, -0.0, 0.199396]` | `[0.337116, -0.000995, 0.200401]` |
| `hole_center_discrepancy_m` | `0.0` | `0.0` (physical & controller both `(0.5, 0.0)`) |
| `peg_aligned_with_hand_z` | `true` | `true` |
| `peg_pointing_down_in_world` | `true` | `true` |

## 4. Shutdown & Parent-Wrapper Parser Root Cause
- **Shutdown status:** `shutdown_mode: "FORCED_EXIT"`, `shutdown_info.shutdown_ok: false`, `shutdown_info.shutdown_timed_out: true` (`15.008s` timeout under Modal gVisor). `CLEAN_SHUTDOWN_VERIFIED` is strictly `false`.
- **Parent-wrapper extraction failure:** `modal_sim_app.py` returned `returncode: 1` / `inline_qualification_report: {}` / `qualification_classification: "BLOCKED"` because `_is_qualification_report_candidate()` did not recognize `kind == "SCENE_INTEGRITY_SMOKE_TEST"` (which uses flat top-level booleans instead of a nested `"verdicts"` dict). Fixed in Phase 2.3W.2 without re-running the job; verified against the verbatim saved report.
