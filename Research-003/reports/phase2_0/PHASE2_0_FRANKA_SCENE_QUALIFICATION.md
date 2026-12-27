# HOROS PROBE-1 — Phase 2.0 Franka Scene Qualification

**Scene Spec Status:** **`TELEMETRY_READY`** (offline schema/code ready); live scene load **`REMOTE_GPU_REQUIRED`** / **`SIMULATOR_RUNTIME_BLOCKED`**.

- **Scene spec:** `Research-003/src/probe1_3d/isaac_live_scene.py` (`physics_dt=0.002 s` / `500 Hz`, `decimation=5` / `100 Hz` control, `20 Hz` obs, `disable_gravity=True` on robot links, `0.350 kg` peg cylinder on `UsdPhysics.FixedJoint`).
- **Controller:** Accepted Smoke-25 controller (`e6fe623`) preserved untouched.
- **Read-only telemetry:** `live_actuator_telemetry.py` (`probe1_actuator_telemetry_v1.1`) preserves unavailable signals strictly as `null` + `UNAVAILABLE`.
- **Live simulator startup/shutdown test:** honestly skipped locally (Isaac Sim 5.1.0 / Lab 2.3.2 absent).
