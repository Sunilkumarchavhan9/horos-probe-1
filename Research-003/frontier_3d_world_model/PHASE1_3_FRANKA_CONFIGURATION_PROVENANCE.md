# HOROS PROBE-1 — Phase 1.3 Franka Configuration Provenance

**Status:** **`PHYSICAL_CONFIGURATION_PARTIALLY_RECOVERED`** *(pinned image/commit provenance recovered from repository; live `FRANKA_PANDA_CFG` runtime values require external container/Modal access)*

---

## 1. Recovered Pinned Stack (From `Dockerfile.isaaclab23` & `BUILD_CONFIGURATION.md`)

| Component | Exact Version / Commit | Source |
| --- | --- | --- |
| Base OS | `ubuntu:22.04` | `Research-003/docker/Dockerfile.isaaclab23:6` |
| Python (container) | `3.11.11` | SHA-256 `2a9920c7a0cd236de33644ed980a13cbbc21058bfdc528febb6081575ed73be3` |
| PyTorch | `2.7.0` (`cu128`) | `Dockerfile.isaaclab23:84` |
| Isaac Sim | `5.1.0` (`isaacsim[all,extscache]==5.1.0`) | `Dockerfile.isaaclab23:85` |
| Isaac Lab | `v2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`) | `Dockerfile.isaaclab23:90` |
| Franka Asset | `franka_ros` (`ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`) | `Dockerfile.isaaclab23:99` |
| Modal Image (Smoke-26) | `im-wL9XuJayzChwRHFFcTmd43` | `PROBE1_EXP001_SMOKE26_LIVE_DIAGNOSTIC_REPORT.md:17` |
| Robot Gravity | `disable_gravity = True` | `Research-003/src/probe1_3d/isaac_live_scene.py:439` |
| Physics Timing | `physics_dt = 0.002 s`, `decimation = 5` (`100 Hz` control) | `Research-003/src/probe1_3d/isaac_live_scene.py:314–315` |

---

## 2. Unrecovered Runtime Parameters (`BLOCKED_ON_EXTERNAL_ACCESS`)

Not vendored locally; requires reading `FRANKA_PANDA_CFG` directly from Isaac Lab commit `37ddf626871758333d6ed89cf64ad702aef127d0` or running `extract_actuator_config_snapshot()` during an authorized diagnostic:
- Actuator `stiffness` and `damping` per joint group (`panda_shoulder`, `panda_forearm`, `panda_hand`)
- Actuator `armature`
- Actuator `effort_limit` / `effort_limit_sim` and `velocity_limit` / `velocity_limit_sim`
- Drive mode (`force` vs. `acceleration`)
- PhysX `solver_position_iteration_count` and `solver_velocity_iteration_count`
- Physical joint friction parameters

*(No values from other Isaac Lab versions were substituted.)*
