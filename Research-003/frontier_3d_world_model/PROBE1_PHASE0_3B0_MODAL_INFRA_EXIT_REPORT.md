# HOROS PROBE-1 — Phase 0.3B.0 Modal Simulation Infrastructure Exit Report

**Milestone:** `PROBE1_PHASE0_3B0_MODAL_INFRA_PACKAGING`
**Branch:** `research/probe1-phase0-3b-container-and-smoke-scaffold`
**Base Commit:** `75be85fe64ebf38f528b4bf41e33932f1005efa0`

## Status Tags

- `IMPLEMENTED_AND_CPU_TESTED`
- `REMOTE_IMAGE_UNBUILT`
- `MODAL_GPU_UNVERIFIED`
- `LIVE_ISAAC_SIM_UNVERIFIED`
- `NO_DATA_GENERATION`
- `NO_MODEL_TRAINING`

## 1. Summary of Changes

1. **Removed Automatic NVIDIA EULA Acceptance:**
   - Removed `ACCEPT_EULA=Y` and `OMNI_KIT_ACCEPT_EULA=YES` from `Research-003/docker/Dockerfile.isaaclab23` and `Research-003/scripts/bootstrap_remote_pod.sh`.
   - `bootstrap_remote_pod.sh`, `run_phase03b_smoke_test.py`, and `modal_sim_app.py` all default to dry-run / preflight-only and fail closed unless explicit human `--execute` and `--accept-nvidia-eula` approvals are provided.
2. **Fixed Preflight Blocker Field Mismatch:**
   - Updated `Research-003/scripts/bootstrap_remote_pod.sh` to read `blocking_reasons` (matching `probe1_3d.runtime_preflight.evaluate_runtime_compatibility()`) instead of `blockers`.
3. **Modal Simulation Infrastructure (`Research-003/src/probe1_3d/modal_sim_infra.py`, `Research-003/scripts/modal_sim_app.py`):**
   - Pinned runtime targets: Isaac Sim `5.1.0`, Isaac Lab `v2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`), Franka `franka_ros` (`ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`), PyTorch `2.7.0`, Python `3.11`.
   - Modal worker configured for `gpu="L40S"`, `memory=32768` (32 GiB), `timeout=3600`.
   - Persistent `modal.Volume` mounts for simulation outputs (`/vol/sim_outputs`) and Kit/Omniverse caches (`/vol/kit_cache`), with smoke-test reports isolated under `/vol/sim_outputs/smoke_test_reports` separately from `/vol/sim_outputs/datasets`.
   - Secure `modal.Secret.from_name("horos-ngc-credentials")` reference with recursive secret redaction (`redact_secrets`) and zero hardcoded tokens.
   - Explicit `HumanApprovalGate` enforcing separate approvals for NVIDIA EULA acceptance, remote image build, GPU provisioning, paid execution, and remote artifact write, with non-empty `approver_identity`.
   - Runtime and GPU attestation schema explicitly documenting that CUDA availability on Modal does not prove Vulkan, RTX, or headless Isaac Sim RGB-D rendering works until live L40S verification is executed.
4. **Hardened Smoke Test & Two-Stage Runner:**
   - `Research-003/scripts/run_phase03b_smoke_test.py` no longer fabricates zeroed wrench/tactile arrays or claims camera success from `CameraCfg` alone; live camera checks validate `320x180` finite RGB and depth buffers, and unwired wrench/tactile readouts report `NOT_IMPLEMENTED`.
   - `Research-003/src/probe1_3d/two_stage_runner.py` explicitly separates `STATIC_PLAN_ONLY` validation (`live_simulator_executed=False`) from unimplemented live execution entry points (`execute_pass1_physics_only`, `execute_pass2_rgbd_replay`), and enforces `initial_state_sha256`, 64-char hex `trajectory_sha256`, `control_hz`/`observation_hz` decimation alignment, and `seed` preservation.

## 2. Verification Scope

- CPU unit tests (`Research-003/tests`) validate all offline Modal configs, dry-run defaults, approval gates, secret redaction, two-stage integrity/alignment checks, and fail-closed smoke-test behavior.
- No remote Modal image build, L40S GPU allocation, live Isaac Sim execution, trajectory generation, or model training was performed.
