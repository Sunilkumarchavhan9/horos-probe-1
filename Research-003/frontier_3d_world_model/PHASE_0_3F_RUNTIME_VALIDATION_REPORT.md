# HOROS PROBE-1 — Phase 0.3F Runtime Validation Report

**Overall Status:** `BLOCKED_BY_APPROVAL`
**Task Trajectories Recorded:** `0`

---

| Check Name | Status | Expected Behavior | Actual Observation |
|---|---|---|---|
| `runtime_initialization` / `vulkan_and_rtx_runtime` | `BLOCKED_BY_APPROVAL` | `vulkaninfo` enumerates NVIDIA L40S, CUDA active, headless RTX rendering verified | Live runtime not launched; awaiting human approvals |
| `franka_articulation_control` | `BLOCKED_BY_APPROVAL` | Franka Panda initialized with observed joint motion `>= 1e-4` rad | Live articulation control not executed |
| `peg_grasp_preparation` | `NOT_VERIFIED` | Physical gripper closure around `0.020` m peg validated | Static `PegGraspPrepSpec` validated; live closure unverified |
| `physics_validation` | `BLOCKED_BY_APPROVAL` | Rigid-body stepping, gravity, friction, numerical stability | Physics stepping not executed |
| `rgbd_camera_validation` | `BLOCKED_BY_APPROVAL` | `workspace_rgbd` and `wrist_rgbd` finite `320x180` RGB + positive depth | Cameras configured statically; live frames not captured |
| `contact_sensor_validation` | `BLOCKED_BY_APPROVAL` | `ContactSensor` initialized (insertion deferred to Phase 0.3G) | `ContactSensor` not initialized in live runtime |
| `wrench_6d_and_tactile` | `NOT_IMPLEMENTED` | 6-axis wrist wrench and 64-taxel tactile array | Explicitly `NOT_IMPLEMENTED`; zero fabricated readings |
