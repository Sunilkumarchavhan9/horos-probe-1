# HOROS PROBE-1 — Phase 1.9 First Real Episode Collection Protocol

**Status:** **Protocol ready; live execution requires separate explicit owner authorization.**

1. **Pre-authorized target:** 1 isolated nominal episode (`p16_nominal_approach_00`) from `Research-003/reports/phase1_6/pilot_plan_manifest.json` (`plan_sha256: e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1`).
2. **Required runtime:** Qualified `Ubuntu 22.04` + `RTX 4090 / L40S` running Isaac Sim `5.1.0` / Isaac Lab `v2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`).
3. **Read-only telemetry sidecar:** Enable `live_actuator_telemetry.py` (`probe1_actuator_telemetry_v1.1`) to capture `FRANKA_PANDA_CFG` (`stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`), solver iterations, raw `100 Hz` `joint_vel`, `joint_acc`, `applied_torque`, and `computed_torque`.
4. **Acceptance gates before scaling to 100 episodes:**
   - Complete `400` control steps / `80` HDF5 frames with exact `1:5` alignment.
   - All numeric signals finite; missing signals strictly `null` + `UNAVAILABLE`.
   - SHA-256 manifest verified.
   - Zero safety/joint-limit/collision violations under accepted Smoke-25 controller (`e6fe623`).
   - Fail closed if any required signal is missing.
