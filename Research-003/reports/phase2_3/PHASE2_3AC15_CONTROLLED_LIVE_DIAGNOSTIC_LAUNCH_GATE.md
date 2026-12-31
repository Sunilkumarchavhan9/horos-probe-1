# HOROS PROBE-1 — Phase 2.3AC.15 Controlled V2.1 Live Diagnostic Launch Authorization Gate

**Date:** 2026-12-31  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Starting HEAD (verified):** `b7680f0` (includes AC.13 `94b1f4a`, AC.14 `bbbf91f`/`931deb5`, and PR #203)  
**Decision:** **`BLOCKED`** *(awaiting owner authorization + pinned Modal image ID + EULA record + Modal SDK environment + NGC secret confirmation)*  
**Live execution occurred:** **NO** (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`)

## 1. Runtime Prerequisite Status
| Prerequisite | Status | Notes |
|---|---|---|
| AC.14 offline preflight | `PASS` | `10 PASS`, `0 FAIL`, `5 NOT_VERIFIED` |
| Diagnostic-only boundaries | `PASS` | `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `retries=0` |
| V2.1 controller SHA-256 | `PASS` | `e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75` |
| Arm B manifest SHA-256 | `PASS` | `254766cdcff8668d02f0a45b3f34f7a7385fd7021702db6b5d768efd75907ca1` |
| Modal GPU config (`L40S`) | `PASS` (config) | `horos-probe1-sim-infra`, `32768 MiB`, `3600 s` timeout; live GPU `NOT_VERIFIED` |
| Isaac Sim `5.1.0` / Isaac Lab `v2.3.2` pins | `PASS` (config) | Verified in `modal_sim_infra.py` and `Dockerfile.isaaclab23`; live import `NOT_VERIFIED` |
| CUDA / Vulkan runtime | `NOT_VERIFIED` | Requires live Modal L40S container probe |
| NVIDIA EULA acceptance record | `BLOCKED` | Not yet provided (`ACCEPT_EULA`: `NOT_SET`, `OMNI_KIT_ACCEPT_EULA`: `NOT_SET`) |
| Pinned Modal image ID | `BLOCKED` | `PINNED_MODAL_IMAGE_ID=None` in source; `HOROS_PINNED_MODAL_IMAGE_ID`: `NOT_SET` |
| Modal Python SDK locally | `BLOCKED` | `modal_installed: False` in `.venv-torch` |
| NGC secret (`horos-ngc-credentials`) | `BLOCKED` | Env vars `NGC_API_KEY`/`NGC_ORG`/`HOROS_USE_NGC_RUNTIME_SECRET`: `NOT_SET` (no values printed) |
| Explicit owner launch authorization | `BLOCKED` | `owner_authorized=False`, `execution_authorized=0` |

## 2. Diagnostic Manifest Validation
Verified `Research-003/configs/phase23ac13_v21_telemetry_01.json`:
- Experiment / Run ID: `phase23ac13-v21-telemetry-01`
- Episode ID: `p16_nominal_approach_v2_00`
- Controller: `probe1_controller_v2_1`
- Control steps: `200` (`100 Hz`), Physics substeps: `1000` (`500 Hz`, `5` per control step)
- Retries: `0`, Training: disabled (`0`), Persistence: disabled (`0`), Dataset writes: disabled (`false`), Promotion to qualified dataset: disabled (`false`)

## 3. Safety Boundary Validation
- All **7** owner-approval safety thresholds remain `None` / `REQUIRES_OWNER_APPROVAL`.
- `--approve-remote-artifact-write` is **excluded** from the diagnostic launch command template.
- `modal_sim_app.py` rejects `output_dir` when `diagnostic_mode=True`.
- `run_single_diagnostic_episode()` runs AC.11 qualification against the default 400-step spec, preventing a 200-step diagnostic PASS from qualifying as a dataset.

## 4. Exact Launch Command Template (DO NOT RUN WITHOUT OWNER AUTHORIZATION)
```bash
python Research-003/scripts/modal_sim_app.py \
  --execute \
  --job-id phase23ac13-v21-telemetry-01 \
  --job-kind phase23p_single_episode \
  --episode-id p16_nominal_approach_v2_00 \
  --controller-version probe1_controller_v2_1 \
  --diagnostic-mode \
  --max-control-steps 200 \
  --arm-b-manifest-path Research-003/reports/phase2_3/phase23ac_arm_b_manifest.json \
  --expected-arm-b-manifest-sha256 254766cdcff8668d02f0a45b3f34f7a7385fd7021702db6b5d768efd75907ca1 \
  --pinned-image-id <PINNED_MODAL_IMAGE_ID> \
  --accept-nvidia-eula \
  --approver <OWNER_IDENTITY> \
  --eula-accepted-at <ISO8601_UTC_TIMESTAMP> \
  --approve-existing-image-use \
  --approve-gpu-provisioning \
  --approve-paid-job-execution \
  --owner-authorized \
  --execution-authorized 1
```

## 5. Expected Artifacts, Logs & Shutdown
- stdout/stderr JSON diagnostic summary (`status`: `DIAGNOSTIC_COMPLETED_GRACEFUL` or explicit abort/shutdown classification) with `persisted=false` and `training_occurred=false`.
- `qualification_evaluation` block (`data_integrity`, `safety_gate_assessment`, `task_outcome`).
- No writes to `/vol/sim_outputs/datasets/`.
- On deadline expiry, `execute_modal_function_call()` invokes `fc.cancel(terminate_containers=True)`.

## 6. Remaining Blockers
1. Explicit owner authorization (`owner_authorized=True`, `execution_authorized=1`).
2. Signed `NvidiaEulaAcceptanceRecord` (approver identity + ISO-8601 UTC timestamp).
3. Pinned immutable Modal image ID (`--pinned-image-id` / `HOROS_PINNED_MODAL_IMAGE_ID`).
4. Confirmation that Modal secret `horos-ngc-credentials` exists on Modal.
5. Launching from an authenticated environment with the Modal Python SDK installed.

## 7. Statement on Live Execution
No Modal job was launched, no L40S GPU was allocated, Isaac Sim was not started, no live episode ran, no datasets were written, and no model training occurred.
