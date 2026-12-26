# HOROS PROBE-1 — Phase 1.2 Physical Parameter Completeness

**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Status:** Incomplete for exact Isaac Lab v2.3.2 actuator/hand fidelity (no unavailable values fabricated).

---

| Physical / Simulator Parameter | Status | Source / Gap |
| --- | --- | --- |
| `panda_link0..panda_link7` mass, CoM, inertia | **Available (pinned)** | `sim_assets.py` (`franka_ros@ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`, Apache-2.0, Gaz et al.) |
| `panda_joint1..panda_joint7` kinematics & URDF limits | **Available (pinned)** | `sim_assets.py` (`PANDA_JOINTS`) |
| `panda_hand` mass, CoM, and inertia | **MISSING / UNRESOLVED** | Not present in `sim_assets.PANDA_INERTIALS`; omitted rather than fabricated. Requires Isaac Lab v2.3.2 USD inspection. |
| Peg fixed-joint transform | **Available (code)** | `isaac_live_scene.py`: `offset_pos_m = (0, 0, 0.1334)`, `offset_quat_wxyz = (1, 0, 0, 0)` relative to `panda_hand` (`+0.107 m` from `panda_link7`). |
| Peg mass, radius, length, inertia | **Available (code/analytic)** | `mass = 0.350 kg`, `r = 0.010 m`, `L = 0.060 m`; uniform solid cylinder tensor computed analytically. |
| Robot link gravity flag | **Available (code)** | `isaac_live_scene.py:439`: `disable_gravity = True`. |
| Peg payload gravity flag | **Available (code)** | `isaac_live_scene.py:457`: `disable_gravity` not set (default `False`). |
| Live `FRANKA_PANDA_CFG` actuator `stiffness` | **MISSING / UNRESOLVED** | Inherited unmodified inside external Isaac Lab v2.3.2 container. |
| Live `FRANKA_PANDA_CFG` actuator `damping` | **MISSING / UNRESOLVED** | Inherited unmodified inside external Isaac Lab v2.3.2 container. |
| Live `FRANKA_PANDA_CFG` `armature` | **MISSING / UNRESOLVED** | Inherited unmodified inside external Isaac Lab v2.3.2 container. |
| Live `FRANKA_PANDA_CFG` `effort_limit` / `velocity_limit` | **MISSING / UNRESOLVED** | Inherited unmodified inside external Isaac Lab v2.3.2 container. |
| PhysX solver position/velocity iterations | **MISSING / UNRESOLVED** | Inherited from Isaac Lab/PhysX defaults; not logged in Smoke-22/24/26. |
| Physical joint friction (static/dynamic/viscous) | **MISSING / UNRESOLVED** | Requires live torque (`applied_torque`/`computed_torque`) + raw `100 Hz` velocity capture. |
