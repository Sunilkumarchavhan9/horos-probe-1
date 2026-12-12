# HOROS PROBE-1 — Phase 0.3A Static Scene Validation Report

**Source:** `Research-003/src/probe1_3d/isaac_peginhole_env.py`  
**Validator:** `validate_static_scene_descriptor(build_isaac_lab_scene_descriptor(IsaacLabPegInHoleEnvConfig()))`

---

## 1. Validation Boundary

| Scene Component | Static Schema & Units | Live Isaac Sim 5.1 Instantiation |
| :--- | :---: | :---: |
| 1. Franka Panda 7-DoF articulation | **PASS** | **BLOCKED** (runtime absent) |
| 2. Peg rigid body (`0.350 kg`, `r=10 mm`, `L=60 mm`) | **PASS** | **BLOCKED** |
| 3. Hole fixture (`depth=35 mm`, `clearance=0.45 mm`) | **PASS** | **BLOCKED** |
| 4. Watertight collision geometry | **PASS** | **BLOCKED** |
| 5. Physics material (`static=0.50`, `dynamic=0.45`, `rest=0.05`) | **PASS** | **BLOCKED** |
| 6. Contact offset (`1 mm`) & rest offset (`0 mm`) | **PASS** | **BLOCKED** |
| 7. Wrist RGB-D camera (`320x180`, `K`, `T_cam_base`) | **PASS** | **BLOCKED** |
| 8. Workspace RGB-D camera (`320x180`, `K`, `T_cam_base`) | **PASS** | **BLOCKED** |
| 9. Six-axis wrench interface | **PASS** | **BLOCKED** |
| 10. Explicit `8x8 x 3` (`64x3`) tactile interface | **PASS** | **BLOCKED** |

**Explicit Disclosure:** Zero physics ticks, zero Isaac Sim rendering, and zero mocked physics substitutions were executed.
