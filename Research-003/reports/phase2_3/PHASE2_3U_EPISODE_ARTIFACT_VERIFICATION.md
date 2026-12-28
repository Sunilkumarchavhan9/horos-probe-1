# HOROS PROBE-1 — Phase 2.3U Episode Artifact Verification (`p16_nominal_approach_00`)

**Date:** 2026-12-28  
**Job ID:** `phase23p-ep00-01`  
**Function Call ID:** `fc-01MAYBDR3B6A91V1KEJ8YRGC0K`  
**Remote Path:** `horos-probe1-sim-outputs:datasets/p16_nominal_approach_00/p16_nominal_approach_00.json`  
**Local Read-Only Verification Path:** `Research-003/experiments/phase23u_verified_ep00/p16_nominal_approach_00.json` (untracked; never committed)  
**Original Episode Status:** Immutable — NOT rerun, NOT modified, NOT deleted.

## Checksum Verification
| Metric | Expected | Actual | Match |
|---|---|---|:---:|
| File size | — | `1,630,300` bytes (1.55 MiB) | — |
| Raw file SHA-256 | `51effc2734ec93eb7877f8d612ad9f4c44bd47a4f2905e6119b2b343ad575e53` | `51effc2734ec93eb7877f8d612ad9f4c44bd47a4f2905e6119b2b343ad575e53` | **PASS** |
| Canonical `payload_sha256` | `29d42f5f1967192addde37e423d92bbfba5206b232a4b4dd034998fed12b1776` | `29d42f5f1967192addde37e423d92bbfba5206b232a4b4dd034998fed12b1776` | **PASS** |

## Schema & Integrity Validation
- `episode_id`: `p16_nominal_approach_00`
- `schema_version`: `probe1_p23p_single_episode_v1.0`
- `controller_commit`: `e6fe623991d75dbd87630bd0a3560fccd5a14315`
- `manifest_plan_sha256`: `e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1`
- `completed_control_steps`: `400` (unique `0..399`, no duplicates)
- `physics_substeps_executed`: `2000`
- `observation_frame_count`: `80`
- Timestamps: strictly increasing `10,000,000` ns → `4,000,000,000` ns (`4.000 s`)
- `validate_first_episode_payload()`: `{"qualified": true, "verdict": "DATASET_QUALIFIED", "num_telemetry_frames": 400, "observation_frame_count": 80, "errors": []}`
- NaN / Inf values: `0`
- Safety aborts: `torque_sat=0`, `torque_viol=0`, `vel_viol=0`, `col_viol=0`
- `shutdown_mode`: `FORCED_EXIT` (`CLEAN_SHUTDOWN_VERIFIED = false`, preserved honestly)
