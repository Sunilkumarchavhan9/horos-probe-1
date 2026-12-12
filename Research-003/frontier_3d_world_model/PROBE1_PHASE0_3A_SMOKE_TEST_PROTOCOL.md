# HOROS PROBE-1 — Phase 0.3A Live Runtime Smoke-Test Protocol

**Status:** Protocol Ready (Requires Separate Human Approval + Approved Ubuntu 22.04 `>=16–24 GB` GPU Host)  
**Prohibition:** Zero task trajectories or benchmark episodes may be recorded during this smoke test.

---

## Staged Execution Protocol (Checks A–K)

1. **Stage 1 — Static Configuration Validation (CPU):**
   - Run `PYTHONPATH=Research-003/src python -m probe1_3d.runtime_preflight` -> require `"status": "READY_FOR_SMOKE_TEST"`.
   - Run `PYTHONPATH=Research-003/src pytest Research-003/tests -v`.
2. **Stage 2 — Simulator Application Startup (Checks A–B):**
   - **A:** Initialize Isaac Sim `5.1.0` `AppLauncher(headless=True, enable_cameras=True)`.
   - **B:** Verify `isaaclab` (`v2.3.2`) `SimulationContext` initializes cleanly.
3. **Stage 3 — Asset Loading & Scene Construction (Checks C–F):**
   - **C:** Load Franka Panda (`FRANKA_PANDA_CFG` or `franka_ros @ ddd2fffd` USD).
   - **D:** Load watertight peg (`0.350 kg`) and hole fixture (`0.45 mm` clearance) meshes.
   - **E:** Construct `InteractiveScene` with physics material (`static=0.50`, `dynamic=0.45`).
   - **F:** Discover `7` revolute joint handles (`panda_joint1..7`) and verify joint limits.
4. **Stage 4 — Physics Initialization & Sensor Rendering (Checks G–K, No Task Execution):**
   - **G:** Capture 1 static `wrist_rgbd` RGB+Depth frame (`320x180`), verify finite depth & intrinsics.
   - **H:** Capture 1 static `workspace_rgbd` RGB+Depth frame (`320x180`), verify finite depth.
   - **I:** Read 1 zero-action idle wrench (`6D`) and tactile array (`64x3`) sample.
   - **J:** Verify `T_cam_base` and sensor calibration consistency; record peak VRAM (`nvidia-smi`).
   - **K:** Cleanly close `SimulationApp` and release GPU resources.
   - **Task Execution:** **STOP** — do not execute task actions or record benchmark episodes.
