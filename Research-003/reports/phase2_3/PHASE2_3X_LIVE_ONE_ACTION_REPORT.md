# HOROS PROBE-1 — Phase 2.3X Live One-Action Report

**Date:** 2026-12-29  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Code HEAD:** `83ac5be307d51db8127d2bfdc0f51347d752c6e7`  
**Verbatim JSON evidence:** [`phase23x_one_action_01_live_report.json`](phase23x_one_action_01_live_report.json) (`7,565` bytes)  
**Evidence SHA-256:** `58082cd8edafb3067c78140f3720b56eb6c817595bbdd95c4dc8041f4dee264f`

## 1. Execution Identifiers & Runtime
| Field | Value |
|---|---|
| Job ID | `phase23x-one-action-01` |
| Job kind | `phase23x_one_action_repaired_smoke_test` |
| Function call ID | `fc-01MAZ298ZX4MFQGCDTPVQVPERX` |
| GPU / Driver | `NVIDIA L40S` (`45508 MiB`), Driver `620.70.10`, CUDA `true`, Vulkan ICD `true` |
| Wall-clock duration | `58s` (`returncode: 0`, `inline_report_validation_errors: []`) |
| Estimated cost | `~$0.038` (warm image cache reused; estimate only, not a provider invoice) |
| Classification | **`ONE_ACTION_QUALIFIED_WITH_FORCED_EXIT`** |
| Isolation | `controller_invocation_count: 1`, `physics_substeps_executed: 5`, `controller_rejected: false`, `live_episode_collected: false`, `persistent_volume_written: false`, `training_occurred: false` |

## 2. All Seven Qualification Verdicts
| Verdict | Result |
|---|---|
| `PRE_ACTION_SCENE_INTEGRITY_VERIFIED` | **`true`** |
| `CONTROLLER_ACTION_COMPUTED` | **`true`** |
| `CONTROLLER_ACTION_VALIDATED` | **`true`** |
| `PHYSICS_SUBSTEPS_COMPLETED` | **`true`** |
| `SAFETY_LIMITS_VERIFIED` | **`true`** |
| `POST_ACTION_SCENE_INTEGRITY_VERIFIED` | **`true`** |
| `ONE_ACTION_REPAIRED_VERIFIED` | **`true`** |

## 3. Pre-Action vs. Post-Action Measurements & Safety Telemetry
- **Attachment joint:** `/World/envs/env_0/PegHandFixedJoint`
- **Pre-action drift:** `pos_err_m = 8.88e-10 m`, `rot_err_rad = 0.0`
- **Post-action drift (after 1 real `compute_action()` + 5 PhysX substeps):** `pos_err_m = 8.95e-8 m` (limit `0.002 m`), `rot_err_rad = 6.91e-4 rad` (limit `0.02 rad`)
- **Hole geometry discrepancy:** `0.0 m` (physical & controller both `(0.5, 0.0)`)
- **Peg orientation:** `peg_aligned_with_hand_z = true`, `peg_pointing_down_in_world = true`
- **Post-action state (`task_stage="approach"`, `operational_mode=0`):**
  - `peg_tip_position_m`: `[0.339394, 0.000008, 0.199354]`
  - `hole_relative_position_m`: `[-0.160606, 0.000008, 0.164354]`
  - `q_rad`: `[0.000003, -0.568964, -0.000004, -2.810070, 0.000054, 2.241008, 0.784994]`
  - `dq_rad_s`: `[0.000602, 0.006009, -0.000815, -0.011162, 0.006244, 0.002950, 0.000414]`
  - `applied_torque_nm` (`== computed_torque_nm`): `[-0.0020, 0.0366, 0.0028, 0.0718, -0.0269, 0.0652, -0.0009]`
  - `contact_force_n`: `[0.0, 0.0, 0.0]` (`AVAILABLE`), `wrench_6d`: `null` (`UNAVAILABLE`)
  - `torque_limit_violation`: `false`, `collision_violation`: `false`

## 4. Shutdown Status
- `shutdown_mode`: **`FORCED_EXIT`** (`shutdown_info.shutdown_ok: false`, `shutdown_info.shutdown_timed_out: true` after `15.007s` under Modal gVisor). `CLEAN_SHUTDOWN_VERIFIED` is strictly `false`.
