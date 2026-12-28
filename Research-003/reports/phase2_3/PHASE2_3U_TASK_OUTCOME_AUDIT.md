# HOROS PROBE-1 — Phase 2.3U Task Outcome Audit (`p16_nominal_approach_00`)

**Date:** 2026-12-28  
**Episode:** `p16_nominal_approach_00`  
**Artifact Raw SHA-256:** `51effc2734ec93eb7877f8d612ad9f4c44bd47a4f2905e6119b2b343ad575e53`

## Separate Classifications
| Dimension | Status | Evidence |
|---|---|---|
| `EPISODE_EXECUTION_COMPLETE` | **TRUE** | 400/400 control steps, 2,000/2,000 physics substeps, 400 controller invocations |
| `DATASET_QUALIFIED` | **TRUE** | `validate_first_episode_payload()` passed with `0` errors |
| `ARTIFACT_PERSISTED_AND_VERIFIED` | **TRUE** | Present in Modal volume; raw SHA-256 & canonical `payload_sha256` match exactly |
| `TASK_SUCCESS` | **FALSE** | Peg tip stopped **25.0 mm above** the hole mouth (`z = 0.060 m` vs. mouth `0.035 m`) with **14.58 mm** radial offset (clearance `0.45 mm`) |
| `FORCED_SHUTDOWN` | **TRUE** | `CLEAN_SHUTDOWN_VERIFIED = false` (`SimulationApp.close()` timed out at `15.007s` under Modal gVisor) |

## Physical Telemetry Summary (All 400 Frames)
- Controller stage counts: `approach`: **388**, `contact`: **11**, `terminal`: **1**
- Non-zero contact-force frames: **15** (filtered wall sensor recorded real transient contact)
- Final frame (step `399`, `t = 4.000s`):
  - `task_stage`: `"terminal"`, `operational_mode`: `4`
  - `peg_tip_position_m`: `[0.499833, 0.000085, 0.060000]`
  - `hole_relative_position_m`: `[0.003423, -0.014315, 0.025000]`
  - `contact_force_n`: `[0.0, 0.0, 0.0]` (`AVAILABLE`), `wrench_6d`: `null` (`UNAVAILABLE`)
  - `peg_tip_z_range_m`: `[0.060000, 0.148901]`
  - `min_radial_hole_error_m`: `0.014575`

## Interpretation
1. **What the controller completed:** Ran all 400 steps deterministically from `FRANKA_HOME_Q_RAD` with zero velocity, executing the `approach → contact → terminal` finite-state machine cleanly without safety aborts.
2. **What the environment physically measured:** Real joint motion, real actuator torques (zero saturation after deterministic home reset!), 15 frames of non-zero contact force, and final hover at `z = 0.060 m`, `14.58 mm` radially from the hole center.
3. **What the dataset validator established:** Complete, finite, timestamp-ordered, schema-compliant, checksum-verified 400-step trajectory suitable for dynamics/world-model research.
4. **What remains unproven:** Successful peg-in-hole insertion (`TASK_SUCCESS` is explicitly **NOT** claimed).
