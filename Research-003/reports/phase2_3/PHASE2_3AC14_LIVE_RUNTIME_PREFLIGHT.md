# HOROS PROBE-1 — Phase 2.3AC.14 Live Isaac Sim Runtime Preflight

**Date:** 2026-12-31  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Starting HEAD (verified):** `6f96032` (synced with `origin`; advanced past `60c1cf3` with paper commits `44e1095` and `6f96032`, preserved)  
**Decision:** **`READY_FOR_OWNER_AUTHORIZATION`** (offline static preflight passed; live runtime capabilities honestly marked `NOT_VERIFIED`)  
**Mode:** STRICTLY OFFLINE (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`)

## 1. Runtime Configuration Inspected
- `Research-003/src/probe1_3d/modal_sim_infra.py`
  - Modal app: `horos-probe1-sim-infra`
  - GPU: `L40S` (`32768 MiB` RAM, timeout `3600 s`)
  - Pinned versions: Isaac Sim `5.1.0`, Isaac Lab `v2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`), Python `3.11.11`, PyTorch `2.7.0` (CUDA 12.8), NumPy `1.26.4`, h5py `3.12.1`, pytest `8.3.4`
  - Secret: `horos-ngc-credentials` (`NGC_API_KEY`, `NGC_ORG`)
  - Volumes: `horos-probe1-sim-outputs`, `horos-probe1-kit-cache`
  - `PINNED_MODAL_IMAGE_ID`: `None` in source (must be supplied via `--pinned-image-id` or `HOROS_PINNED_MODAL_IMAGE_ID` for immutable runs)
- `Research-003/docker/Dockerfile.isaaclab23`
  - Pins `isaacsim[all,extscache]==5.1.0`
  - Installs `libvulkan1`, `vulkan-tools`, GL/EGL libs, and fallback `/etc/vulkan/icd.d/nvidia_icd.json`
  - Does **not** bake NVIDIA EULA acceptance into image ENV
- `Research-003/scripts/modal_sim_app.py`
  - Supports `--diagnostic-mode`, `--max-control-steps`, and forbids remote `output_dir` / persistence in diagnostic mode

## 2. Verified Capabilities (`PASS`)
- `execution_boundaries_disabled`: `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`
- `ac13_config_exists` & `ac13_config_schema_and_limits`: `phase23ac13-v21-telemetry-01` / `probe1_controller_v2_1` / `p16_nominal_approach_v2_00` / `200` control steps / `1000` physics substeps / `500 Hz` physics / `100 Hz` control / `retries=0` / all persistence & dataset-write flags `false`
- `controller_sha256`: `e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75` (exact match across disk, AC.13 config, and provenance resolver)
- `arm_b_manifest_sha256`: `254766cdcff8668d02f0a45b3f34f7a7385fd7021702db6b5d768efd75907ca1` (exact match across disk, AC.13 config, and `load_and_verify_arm_b_manifest()`)
- `isaacsim_version_pin`: `5.1.0`
- `modal_gpu_config`: `L40S`
- `dockerfile_pins_and_vulkan_deps`: verified in `Dockerfile.isaaclab23`
- `modal_entrypoint_diagnostic_guard`: verified in `modal_sim_app.py`
- `owner_approval_boundaries_intact`: all 7 owner-approval thresholds remain `None` / `REQUIRES_OWNER_APPROVAL`

## 3. Capabilities Not Verified Offline (`NOT_VERIFIED`)
These can only be verified inside a live Modal L40S container and are **never** reported as `PASS` offline:
- `pinned_modal_image_id` (not hardcoded in source)
- `live_cuda_available`
- `live_vulkan_available`
- `live_isaacsim_import`
- `live_modal_secret_present`

## 4. GPU & Isaac Sim Blockers
- No static blockers (`blockers: []`).
- Live launch requires explicit owner authorization, NVIDIA EULA acceptance record, and confirming/supplying the Modal image ID and NGC secret.

## 5. Diagnostic Configuration Verification
- `Research-003/configs/phase23ac13_v21_telemetry_01.json` is now actively consumed and validated by `Research-003/src/probe1_world_model/phase23ac14_runtime_preflight.py` (CLI + `run_ac14_runtime_preflight()`).

## 6. Safety & Execution Boundaries
- `TRAINING_PERMITTED=0`
- `EXECUTION_AUTHORIZED=0`
- `PERSISTENCE_ENABLED=0`
- Zero Modal launches, zero GPU allocations, zero Isaac Sim runs, zero dataset writes, zero training, zero controller changes, zero threshold approvals.

## 7. Remaining Risks
- Live PhysX 5.1.0 `ContactSensor.data.force_matrix_w` 500 Hz substep behavior and graceful container shutdown remain untested until the owner-authorized 200-step diagnostic runs.

## 8. Exact Next Action
Explicit owner authorization to launch the single **200-step diagnostic-only** run `phase23ac13-v21-telemetry-01` (`probe1_controller_v2_1`, `p16_nominal_approach_v2_00`, `retries=0`, `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`) on Modal L40S.
