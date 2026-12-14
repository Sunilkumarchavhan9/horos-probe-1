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

6. Only then run the separately authorized live smoke test. Do not generate benchmark trajectories or train models as part of Phase 0.3B.0.

---

## 7. Phase 0.3B.1 — Runtime Stabilization & Real Franka Peg-in-Hole Scene Update

1. **Stabilized Runtime Image (`Research-003/docker/Dockerfile.isaaclab23`, `Research-003/docker/BUILD_CONFIGURATION.md`):**
   - Replaced unpinned `apt-get install python3.11` with an official Python `3.11.11` source build (`https://www.python.org/ftp/python/3.11.11/Python-3.11.11.tar.xz`) verified with SHA-256 `2a9920c7a0cd236de33644ed980a13cbbc21058bfdc528febb6081575ed73be3`.
   - Pinned all pip packages with exact versions (`pip==24.3.1`, `setuptools==75.6.0`, `wheel==0.45.1`, `torch==2.7.0`, `torchvision==0.22.0`, `isaacsim[all,extscache]==5.1.0`, `numpy==1.26.4`, `h5py==3.12.1`, `pytest==8.3.4`).
2. **Real Isaac Lab Franka Peg-in-Hole Scene (`Research-003/src/probe1_3d/isaac_live_scene.py`, `Research-003/scripts/run_phase03b_smoke_test.py`):**
   - Implemented `LivePegInHoleSceneSpec`, `TableSpec`, `PegRigidBodySpec`, `HoleFixtureSpec` (4-wall hollow aperture with real collision geometry), and `build_isaac_lab_interactive_scene_cfg()` using Isaac Lab `InteractiveSceneCfg`, `ArticulationCfg` (`FRANKA_PANDA_CFG`), `RigidObjectCfg`, `ContactSensorCfg`, and `CameraCfg`.
3. **Sensor Validation & Honest Status Reporting:**
   - Implemented `validate_rgbd_sensor_output()` (RGB + positive finite depth) and `validate_contact_and_wrench_outputs()` (finite 3D contact forces + 6-axis wrench validation).
   - Unwired 6-axis wrist wrench (`wrench_6d`) and 64-taxel visuotactile (`tactile_sensor`) readouts continue to report `NOT_IMPLEMENTED` rather than fabricating readings.
4. **Remaining Blockers Requiring Explicit Human Approval:**
   - Remote Modal image build (`REMOTE_IMAGE_UNBUILT`).
   - Modal L40S GPU provisioning & Vulkan/RTX headless RGB-D verification (`MODAL_GPU_UNVERIFIED`, `LIVE_ISAAC_SIM_UNVERIFIED`).
