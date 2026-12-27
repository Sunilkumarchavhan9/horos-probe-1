# HOROS PROBE-1 — Phase 2.2 Franka Backend Report

- **Backend Implementation Status:** `FRANKA_BACKEND_READY` (unit-tested with explicit synthetic doubles)
- **Live Scene Status:** `OWNER_APPROVAL_REQUIRED` (`FRANKA_SCENE_READY: false` until live container execution)
- **Live Episode Status:** `LIVE_EPISODE_NOT_AUTHORIZED` (`EPISODE_READY: false`)
- **Machine-Readable Artifact:** `Research-003/reports/phase2_2/franka_backend_qualification.json`

## Completed Implementation (`IsaacLabFrankaBackend` in `phase21_episode_collector.py`)
The incomplete Phase 2.1 placeholder has been replaced with the complete lifecycle implementation:
1. **`start()`**: Initializes `SimulationApp`, `SimulationContext(dt=0.002, device=device)`, `InteractiveScene(build_peg_in_hole_interactive_scene_cfg(spec, num_envs=1))`, binds `robot`, `peg`, and `peg_contact_sensor`, validates `>= 7` articulation joints, captures `extract_actuator_config_snapshot()`, and binds the accepted untouched Smoke-25 `FrankaPegInHoleController` (`e6fe623991d75dbd87630bd0a3560fccd5a14315`). Cleans up cleanly on any failure.
2. **`reset_episode()`**: Resets simulation context and controller seed, returns initial readback `q_rad`, `dq_rad_s`, and `joint_names`.
3. **`step_control()`**: Reads current state + filtered peg-wall contact force (`extract_filtered_peg_wall_contact_force` — never falls back to unfiltered `net_forces_w`), computes targets via the untouched Smoke-25 controller, executes `5` physics substeps (`500 Hz`), updates scene buffers, and reads post-step raw articulation states, torques (when exposed), and peg-tip kinematics.
4. **`shutdown()`**: Stops `SimulationContext`, releases scene/controller references, closes `SimulationApp` cleanly and idempotently.

## Verification
- CPU unit tests (`test_phase22_isaaclab_backend.py`) verify the full lifecycle, 5-substep execution, 7-joint guard + exception cleanup, honest `null` / `UNAVAILABLE` torque handling, and idempotent shutdown.
- Live Isaac Sim execution test skips honestly pending owner-approved Modal `L40S` provisioning.
