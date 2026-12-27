# HOROS PROBE-1 — Phase 2.1 Franka Scene Validation

- **Status:** `BLOCKED` (live scene load requires authorized remote Ubuntu 22.04 / Isaac Sim 5.1.0 / Isaac Lab v2.3.2 runtime)
- **Machine-Readable Artifact:** `Research-003/reports/phase2_1/franka_scene_qualification.json`

## Preserved Assets & Controller
- **Scene spec:** `Research-003/src/probe1_3d/isaac_live_scene.py` (`TableSpec`, `PegRigidBodySpec`, `HoleFixtureSpec`, `PegHandAttachmentSpec`)
- **Controller:** `Research-003/src/probe1_3d/franka_peginhole_controller.py` (accepted Smoke-25 commit `e6fe623991d75dbd87630bd0a3560fccd5a14315`, untouched)
- **Telemetry:** `Research-003/src/probe1_3d/live_actuator_telemetry.py` (read-only)

## Configured vs. Measured Status
- Configured frequencies: `500 Hz` physics (`dt = 0.002 s`), `100 Hz` control, `20 Hz` observation, `100 Hz` raw telemetry.
- Measured runtime values: **NOT YET MEASURED** (`live_scene_loaded: false`, `live_values_measured: false`).
- Unresolved live parameters remain explicitly unverified until one authorized live episode executes inside the qualified container:
  - `FRANKA_PANDA_CFG` resolved `stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`
  - `panda_hand` USD mass/inertia
  - PhysX solver iteration counts
  - Live `applied_joint_efforts_nm`, `computed_joint_efforts_nm`, `contact_force_n`, `wrench_6d`
