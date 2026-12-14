# HOROS PROBE-1 — Phase 0.3D Implementation Audit

**Repository:** `Sunilkumarchavhan9/horos-probe-1`
**Audited `main` Commit:** `a3810d6` (PR #119 merged)
**Status:** `CPU_AUDITED_LIVE_RUNTIME_UNVERIFIED`

---

## 1. Executive Summary

The merged Phase 0.3B / 0.3B.1 / 0.3C stack provides a deterministic CPU-tested configuration, pinned container (`Dockerfile.isaaclab23`), Modal L40S orchestration (`modal_sim_app.py`, `modal_sim_infra.py`), Isaac Lab `InteractiveSceneCfg` builder (`isaac_live_scene.py`), and fail-closed smoke test (`run_phase03b_smoke_test.py`). However, **live Isaac Sim 5.1.0 execution and Modal L40S Vulkan/RTX rendering remain unverified**, and several physical/control gaps must be closed before trajectory collection.

---

## 2. Area-by-Area Audit

### A. Simulation Runtime (`isaac_live_scene.py`, `run_phase03b_smoke_test.py`)
- **Current Implementation:** `SimulationCfg(dt=0.002, device="cuda:0")`, `InteractiveScene(scene_cfg)`, `sim.reset()`, `decimation=5` (`500 Hz` physics / `100 Hz` control), `scene.write_data_to_sim()`, `sim.step(render=True)`, `scene.update(dt=0.002)`, `finally: simulation_app.close()`.
- **Verified (Static/CPU):** Timestep/decimation validation, fail-closed `runtime_preflight` before `AppLauncher` import.
- **Unverified (Requires Live Runtime):** Actual `AppLauncher(headless=True, enable_cameras=True)` startup, Kit extension loading, GPU memory footprint, clean shutdown on Modal L40S.
- **Defects / Risks:**
  1. `SimulationCfg` does not explicitly bind a deterministic `seed` or `torch.manual_seed` for reproducible physics initialization.
  2. `run_phase03b_smoke_test.py` indexes `scene["wrist_rgbd"]` unconditionally, assuming `enable_cameras=True`.

### B. Franka Robot (`isaac_live_scene.py`, `sim_assets.py`)
- **Current Implementation:** `FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")` with `activate_contact_sensors=True`; `sim_assets.py` pins `franka_ros` (`ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`, 7 revolute joints `panda_joint1..7`).
- **Verified (Static/CPU):** URDF kinematics, joint names/limits, `InteractiveSceneCfg` wiring under mocked `isaaclab`.
- **Unverified (Requires Live Runtime):** Actual `FRANKA_PANDA_CFG` USD asset resolution, actuator PD gains, root pose, and controlled joint motion.
- **Defects / Risks:**
  1. **Zero action application:** `run_phase03b_smoke_test.py` never calls `set_joint_position_target()` or `set_joint_effort_target()`, so controlled robot movement is unexercised.
  2. **Detached peg:** `peg` (`{ENV_REGEX_NS}/Peg`) is an unattached dynamic `RigidObjectCfg` at `(0.50, 0.0, 0.120)` rather than grasped by `panda_hand` fingers or mounted via a fixed joint to `panda_link8`.

### C. Peg-and-Hole Physical Environment (`isaac_live_scene.py`)
- **Current Implementation:**
  - `TableSpec`: `size=(1.0, 1.2, 0.05)` m at `(0.50, 0.0, -0.025)` m (top at `z = 0.000` m).
  - `HoleFixtureSpec`: 4 kinematic `CuboidCfg` walls around `(0.50, 0.0)` with `hole_radius_m=0.01045` m, `hole_depth_m=0.035` m (`z in [0.000, 0.035]` m, flush on table top).
  - `PegRigidBodySpec`: dynamic `CylinderCfg` (`mass=0.350` kg, `radius=0.010` m, `length=0.060` m) at `(0.50, 0.0, 0.120)` m (`bottom = 0.090` m, zero initial intersection).
  - `PhysicsMaterialConfig`: `static_friction=0.50`, `dynamic_friction=0.45`, `restitution=0.05`, `contact_offset_m=0.001`, `rest_offset_m=0.0`.
- **Defects / Risks:**
  1. 4-wall cuboid socket forms a *square* aperture (corner diagonal clearance `4.78` mm vs `0.45` mm wall-center clearance); acceptable for initial collision qualification, but a concave-decomposed cylindrical socket is needed for isotropic clearance.

### D. Contact Sensing (`isaac_live_scene.py`, `run_phase03b_smoke_test.py`)
- **Current Implementation:** `ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Peg", update_period=0.0, history_length=1, filter_prim_paths_expr=["{ENV_REGEX_NS}/HoleFixture/wall_.*"])`.
- **Defects / Risks:**
  1. In `run_phase03b_smoke_test.py`, `peg` starts `0.055` m above the hole and steps only `5 * 0.002 = 0.010` s (~`0.49` mm free fall), so **peg-to-hole contact never occurs during the smoke test** (`net_forces_w` remains `[0, 0, 0]`).
  2. `validate_contact_and_wrench_outputs()` checks `net_forces_w`, whereas distinguishing peg-to-hole-wall contact from table contact requires reading `force_matrix_w` (populated by `filter_prim_paths_expr`).

### E. RGB-D Cameras (`isaac_live_scene.py`)
- **Current Implementation:** `wrist_rgbd` (`{ENV_REGEX_NS}/Robot/panda_hand/wrist_rgbd`) and `workspace_rgbd` (`{ENV_REGEX_NS}/workspace_rgbd`), both `320x180`, `PinholeCameraCfg`, `OffsetCfg(..., convention="ros")`, `["rgb", "distance_to_image_plane"]`, plus `/World/DomeLight`.
- **Distinction:** Both cameras are **configured**, NOT **verified** to produce valid RGB-D observations.
- **Defects / Risks:**
  1. `workspace_rgbd` at `(0.85, 0.0, 0.35)` with `rot=(0.5, 0.5, -0.5, -0.5)` points horizontally along `-X` rather than pitched downward toward the hole at `(0.50, 0.0, 0.035)`; live FOV/occlusion inspection is required.

### F. Missing Sensor Implementations (`NOT_IMPLEMENTED`)
- **`wrench_6d`:** Marked `NOT_IMPLEMENTED`. Future integration spec: 6-axis `[Fx, Fy, Fz (N), Tx, Ty, Tz (N*m)]` at `100 Hz` control / `20 Hz` observation alignment in `panda_link8` flange frame, finite `(6,)` `float32` tensor validated against articulated joint/body wrench sensor.
- **`tactile_sensor`:** Marked `NOT_IMPLEMENTED`. Future integration spec: `8x8` (`(64, 3)`) per-taxel 3D force array in `sensor_local_N` (`N`) at `20 Hz` observation rate, finite `float32`, validated against TacSL / visuotactile contact array.

### G. Modal Runtime Audit (`Dockerfile.isaaclab23`, `modal_sim_app.py`, `modal_sim_infra.py`)
- **Verified:** Pinned Python `3.11.11` SHA-256 (`2a9920c7a0cd236de33644ed980a13cbbc21058bfdc528febb6081575ed73be3`), `gpu="L40S"`, `memory=32768`, `timeout=3600`, persistent Volumes (`horos-probe1-sim-outputs`, `horos-probe1-kit-cache`), `XDG_CACHE_HOME`/`OMNI_CACHE_DIR` mapped to `/vol/kit_cache`, `Research-003/` mounted via `add_local_dir()`, explicit `HumanApprovalGate`, dry-run default.
- **Critical Distinction:** CUDA availability on Modal L40S **does not** prove Vulkan, RTX ray-tracing, or headless RGB-D rendering works inside Modal's container runtime; only a separately approved live smoke test can establish this.
