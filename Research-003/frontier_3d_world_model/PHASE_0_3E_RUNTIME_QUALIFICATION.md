# HOROS PROBE-1 — Phase 0.3E Runtime Qualification

**Branch:** `research/probe1-phase0-3e-runtime-qualification`
**Entrypoint:** `Research-003/scripts/run_phase03e_qualification.py`
**Evaluator:** `Research-003/src/probe1_3d/runtime_qualification.py`
**Status:** `PREPARED_AND_CPU_TESTED` (`LIVE_RUNTIME_NOT_EXECUTED`)

---

## 1. Purpose

Provide a single, reproducible, fail-closed qualification entrypoint that evaluates all 6 required runtime stages for the pinned Isaac Sim `5.1.0` / Isaac Lab `v2.3.2` / Python `3.11.11` / Franka Panda peg-in-hole stack on Modal `L40S`.

## 2. Explicit Qualification Stages

1. `static_configuration_validation` — URDF structure, static scene descriptor, `LivePegInHoleSceneSpec`, and host preflight.
2. `runtime_initialization_validation` — Pinned `isaacsim == 5.1.0`, `isaaclab == v2.3.2`, `python == 3.11.11`, CUDA availability, GPU identity, Vulkan ICD / `vulkaninfo` availability, and headless `AppLauncher(headless=True, enable_cameras=True)`.
3. `robot_articulation_validation` — `FRANKA_PANDA_CFG` initialization (`is_initialized == True`, `num_joints >= 7`) and verified joint motion (`delta_q > 1e-4` rad) under `set_joint_position_target()`.
4. `physics_stepping_validation` — `table`, `peg`, and 4 `hole_wall_*` rigid bodies initialized and stepped via `scene.write_data_to_sim()`, `sim.step(render=True)`, `scene.update(dt=...)`.
5. `camera_rendering_validation` — `wrist_rgbd` and `workspace_rgbd` produce finite `(1, 180, 320, 3|4)` RGB and strictly positive finite `(1, 180, 320)` depth frames.
6. `contact_sensor_validation` — `peg_contact_sensor` records finite non-zero `net_forces_w` (`>= 1e-3` N) and `force_matrix_w` from actual simulation interaction.

## 3. Governance & Restrictions

- Default invocation runs in dry-run / static-only mode (`overall_status = "NOT_VERIFIED"`).
- Live execution requires explicit `--execute --accept-nvidia-eula` on a qualified host or approved Modal L40S worker.
- No Modal workloads, remote image builds, GPU provisioning, or EULA acceptances were executed in this task.
