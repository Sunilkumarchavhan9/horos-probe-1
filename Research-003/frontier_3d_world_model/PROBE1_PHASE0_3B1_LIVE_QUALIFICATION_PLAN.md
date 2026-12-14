# HOROS PROBE-1 — Phase 0.3B.1 Approval-Gated Live Qualification Plan

**Status:** `PENDING_EXPLICIT_HUMAN_APPROVAL`
**Target Runtime:** Isaac Sim `5.1.0` + Isaac Lab `v2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`) + Python `3.11.11` on Modal NVIDIA `L40S` (`48 GB` VRAM, `32 GiB` RAM)

> **Governance Notice:** No NVIDIA EULA has been accepted, no remote image has been built, no Modal GPU has been provisioned, and no paid execution has been launched. Every stage below requires its own explicit human approval.

---

## Stage 1 — Remote Image Build (`approve_remote_image_build`)

- **Gate:** Explicit human approval of `approve_remote_image_build=True`, `nvidia_eula_accepted=True`, and non-empty `approver_identity`.
- **Source:** `Research-003/docker/Dockerfile.isaaclab23` (verified Python `3.11.11` SHA-256 `2a9920c7a0cd236de33644ed980a13cbbc21058bfdc528febb6081575ed73be3`, pinned `torch==2.7.0`, `isaacsim[all,extscache]==5.1.0`, Isaac Lab `v2.3.2`, `franka_ros` `ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`).
- **Verification Target:** Image builds cleanly on Modal builder and passes `/opt/isaac_venv/bin/python --version` (`3.11.11`) without runtime EULA baked in.
- **Stop / Failure Condition:** Any checksum mismatch, missing Vulkan ICD libraries, or Isaac Lab install failure blocks Stage 2.

## Stage 2 — Modal L40S Provisioning (`approve_gpu_provisioning`)

- **Gate:** Explicit human approval of `approve_gpu_provisioning=True` and budget cap.
- **Configuration:** `ModalSimInfraConfig` (`gpu="L40S"`, `memory=32768`, `timeout=3600`, volumes `horos-probe1-sim-outputs` and `horos-probe1-kit-cache`, secret `horos-ngc-credentials`).
- **Verification Target:** `nvidia-smi` reports `NVIDIA L40S`, driver `>= 580.65.06`, VRAM `>= 24576 MiB`, and `probe1_3d.runtime_preflight` returns `READY_FOR_SMOKE_TEST`.

## Stage 3 — Isaac Sim Headless Startup (`nvidia_eula_accepted` + `approve_paid_job_execution`)

- **Gate:** Explicit human acceptance of NVIDIA Isaac Sim EULA (`--accept-nvidia-eula`) and `approve_paid_job_execution=True`.
- **Execution:** `AppLauncher(headless=True, enable_cameras=True)` + `SimulationContext(SimulationCfg(dt=0.002, device="cuda:0"))`.
- **Verification Target:** Clean Kit/Omniverse startup, CUDA device active, Vulkan/RTX extensions initialized (confirming Modal container supports headless RGB-D, which CUDA alone does not guarantee), and clean `simulation_app.close()`.

## Stage 4 — Franka Peg-in-Hole Live Scene (`approve_paid_job_execution`)

- **Execution:** `InteractiveScene(build_isaac_lab_interactive_scene_cfg(LivePegInHoleSceneSpec(enable_cameras=True)))` followed by `sim.reset()` and `spec.decimation` physics steps (`scene.write_data_to_sim()`, `sim.step(render=True)`, `scene.update(dt=spec.physics_dt)`).
- **Verification Target:**
  - `robot` (`FRANKA_PANDA_CFG`): `is_initialized == True`, `num_joints >= 7`.
  - `table`, `peg`, and 4 hollow `hole_wall_*` rigid bodies: `is_initialized == True`.

## Stage 5 — Contact and RGB-D Verification (`approve_remote_artifact_write`)

- **Gate:** Explicit human approval of `approve_remote_artifact_write=True` to commit `phase03b_smoke_test_report.json` under `/vol/sim_outputs/smoke_test_reports` (isolated from `/vol/sim_outputs/datasets`).
- **Verification Target:**
  - `wrist_rgbd` and `workspace_rgbd`: `320x180` finite RGB + positive finite `distance_to_image_plane` depth.
  - `peg_contact_sensor`: finite `(..., 3)` `net_forces_w` tensor.
  - `wrench_6d` and `tactile_sensor`: remain explicitly reported as `NOT_IMPLEMENTED` until physically wired.
  - `task_trajectories_recorded == 0` (smoke qualification only; zero dataset generation).
