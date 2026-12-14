# HOROS PROBE-1 — Phase 0.3B.0 Modal Simulation Infrastructure Exit Report

**Milestone:** `PROBE1_PHASE0_3B0_MODAL_INFRA_PACKAGING`
**Branch:** `research/probe1-phase0-3b-container-and-smoke-scaffold`
**PR Base Commit:** `e5e41d55426304c673598b12a7c4f2bec6f61a9c`

## Status Tags

- `IMPLEMENTED_AND_CPU_TESTED` — Research-003 CPU suite: **51 passed in 0.39s** on GitHub Actions run [#13](https://github.com/Sunilkumarchavhan9/horos-probe-1/actions/runs/49225683799)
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
   - `Research-003/scripts/run_phase03b_smoke_test.py` no longer fabricates wrench/tactile arrays or claims camera success from `CameraCfg` alone; live camera checks validate `320x180` RGB/depth buffers, finite values, and positive depth. Wrench/tactile, live peg/hole rigid-body scene construction, and contact interaction explicitly report `NOT_IMPLEMENTED`; static descriptors are not presented as live physics evidence.
   - `Research-003/src/probe1_3d/two_stage_runner.py` explicitly separates `STATIC_PLAN_ONLY` validation (`live_simulator_executed=False`) from unimplemented live execution entry points (`execute_pass1_physics_only`, `execute_pass2_rgbd_replay`), and enforces `initial_state_sha256`, 64-char hex `trajectory_sha256`, `control_hz`/`observation_hz` decimation alignment, and `seed` preservation.

## 2. Verification Scope

- CPU unit tests (`Research-003/tests`) validate all offline Modal configs, dry-run defaults, approval gates, secret redaction, two-stage integrity/alignment checks, and fail-closed smoke-test behavior.
- No remote Modal image build, L40S GPU allocation, live Isaac Sim execution, trajectory generation, or model training was performed.


## 3. CPU Verification

Command executed by the repository's pull-request workflow:

```bash
PYTHONPATH=Research-003/src pytest Research-003/tests -v
```

Result: **51 passed in 0.39s** (Python 3.12, CPU-only). The first CI attempt exposed a VRAM-query regression-test mismatch; the helper was corrected to query `memory.total`, and the subsequent PR workflow passed all 51 tests.

## 4. Current Modal API Verification

The implementation uses documented Modal Python SDK interfaces:
- `gpu="L40S"`, function `memory` and `timeout`: https://modal.com/docs/sdk/py/latest/Function
- Dockerfile-backed image: https://modal.com/docs/sdk/py/latest/Image
- Persistent Volumes and explicit `commit()`: https://modal.com/docs/sdk/py/latest/Volume
- Named Secrets: https://modal.com/docs/sdk/py/latest/Secret

These documents confirm API availability, not Isaac Sim graphics compatibility.

## 5. Unresolved Findings / Qualification Blockers

1. **No remote image build or Modal deployment:** The Dockerfile has not been built on Modal. L40S allocation, host driver, CUDA, Vulkan, RTX extensions, Kit startup, and headless RGB-D output remain unverified.
2. **Modal graphics compatibility is not established by CUDA:** Modal documents L40S GPU support, but its SDK docs do not certify Isaac Sim 5.1.0 Vulkan/RTX camera rendering in its container runtime. An external experiment reports partial Isaac Sim 5.1.0 + Modal L40S Vulkan/RTX initialization, but it is not HOROS evidence and does not replace our RGB-D qualification: https://github.com/xiaoqianran/modal-Isaac-Sim
3. **Ubuntu 22.04 Python package pin:** Ubuntu Jammy's published `python3.11` package candidate is `3.11.0~rc1` in `universe`, not a current stable Python 3.11 patch release. The image has not been built; replace this with a controlled, exact stable Python 3.11.x source before image qualification. References: https://packages.ubuntu.com/jammy-updates/python3.11 and https://ubuntu.com/developers/docs/reference/availability/python/
4. **Live physical scene remains incomplete:** The smoke test explicitly marks peg/hole rigid-body scene construction and contact interaction `NOT_IMPLEMENTED`. It must not be called a complete physical peg-in-hole validation. The Franka articulation and camera checks still require a qualified live runtime.
5. **Sensor interface gaps:** Six-axis wrench and tactile sensor readouts remain `NOT_IMPLEMENTED`; no synthetic zero measurements are emitted.
6. **Two-stage execution is a contract only:** Snapshot creation/restoration, deterministic replay, camera/physics timestamp alignment, and measured compute savings have not been implemented or benchmarked. Pass 1 and Pass 2 execution entry points deliberately raise `NotImplementedError`.

## 6. Required Next Steps Before Live Qualification

1. Replace the Jammy Python 3.11 RC package with an exact stable Python 3.11.x installation and record its digest/version.
2. Complete real USD rigid-body/collider construction for the peg and hole fixture; keep contact interaction marked unavailable until a real interaction check exists.
3. Verify the pinned Franka articulation is spawned and initialized in the actual scene.
4. Review Modal region/capacity and cost separately; do not infer graphics support from GPU availability.
5. Obtain separate explicit human approvals for remote image build, NVIDIA license acceptance, L40S provisioning, paid execution, and artifact writes.
6. Only then run the separately authorized live smoke test. Do not generate benchmark trajectories or train models as part of Phase 0.3B.0.
