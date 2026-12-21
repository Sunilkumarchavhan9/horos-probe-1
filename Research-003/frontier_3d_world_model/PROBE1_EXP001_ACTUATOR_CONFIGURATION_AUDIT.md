# HOROS PROBE-1 — Live Franka Actuator Configuration Audit

**Audit Type:** Offline read-only source audit (no live simulator configuration modified)  
**Baseline Commit:** `3aaf939eb90d8753079d406a4e0e558a21b89747`  
**Controller Code-Under-Test:** `e6fe623` (`FrankaPegInHoleController`, untouched)

---

## 1. Source File & Line References

| Component | Source File & Lines | Actual Configured Value / Behavior |
| --- | --- | --- |
| Robot asset import | `Research-003/src/probe1_3d/isaac_live_scene.py:422` | `from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG` |
| Robot cfg instantiation | `Research-003/src/probe1_3d/isaac_live_scene.py:435` | `robot_cfg = FRANKA_PANDA_CFG.replace(prim_path=spec.robot_prim_path)` |
| Robot contact sensors | `Research-003/src/probe1_3d/isaac_live_scene.py:437` | `robot_cfg.spawn.activate_contact_sensors = True` |
| Robot gravity | `Research-003/src/probe1_3d/isaac_live_scene.py:439` | `robot_cfg.spawn.rigid_props.disable_gravity = True` |
| **Peg rigid body gravity** | `Research-003/src/probe1_3d/isaac_live_scene.py:452–464` | **`rigid_body_enabled=True`, `mass=0.350 kg`, `disable_gravity` NOT set (inherits default `False`)** |
| Peg-to-hand joint | `Research-003/src/probe1_3d/isaac_live_scene.py:106–118, 286–307` | `UsdPhysics.FixedJoint`, offset `(0.0, 0.0, 0.1334) m` |
| Contact material (peg/walls) | `Research-003/src/probe1_3d/isaac_live_scene.py:424–428` | `RigidBodyMaterialCfg(static_friction, dynamic_friction, restitution)` from `LivePegInHoleSceneSpec.material` |
| Physics timestep / decimation | `Research-003/src/probe1_3d/isaac_live_scene.py:314–315` | `physics_dt = 0.002 s` (`500 Hz`), `decimation = 5` → control loop **`100 Hz` (`0.01 s`)** |
| Observation aggregation | `collection_manifest.json` (`camera_calibration_json`) | `control_hz = 100`, `observation_hz = 20`, `substeps_per_obs = 5`, `causal_window_end_5_to_1` |
| Actuator target write | `Research-003/src/probe1_3d/trajectory_collector.py:1051–1053` | `cmd_t = franka.data.joint_pos.clone(); cmd_t[0, :7] = s_res.q_target; franka.set_joint_position_target(cmd_t)` |
| Physics step loop | `Research-003/src/probe1_3d/trajectory_collector.py:1059–1063` | 5× `{scene.write_data_to_sim(); sim.step(render=...); scene.update(dt=0.002)}` |
| Joint effort telemetry | `Research-003/src/probe1_3d/trajectory_collector.py:1081` | **`"joint_efforts_nm": "UNAVAILABLE"`** (not logged) |

---

## 2. Explicit Parameter Availability Matrix

| Parameter | Status in Repository | Value / Note |
| --- | --- | --- |
| Position-drive stiffness (`stiffness`) | **UNVERIFIED_EXTERNAL_CFG** | Inherited unmodified from `FRANKA_PANDA_CFG` inside Modal image `im-wL9XuJayzChwRHFFcTmd43` (not vendored locally). |
| Position-drive damping (`damping`) | **UNVERIFIED_EXTERNAL_CFG** | Inherited unmodified from `FRANKA_PANDA_CFG`. |
| Armature (`armature`) | **UNVERIFIED_EXTERNAL_CFG** | Inherited unmodified from `FRANKA_PANDA_CFG`. |
| Effort limits (`effort_limit_sim` / `effort_limit`) | **UNVERIFIED_EXTERNAL_CFG** | Inherited unmodified from `FRANKA_PANDA_CFG`. |
| Actuator velocity limits | **UNVERIFIED_EXTERNAL_CFG** | Inherited unmodified from `FRANKA_PANDA_CFG`. Controller-side limit: `FRANKA_MAX_JOINT_VEL_RAD_S`. |
| Joint static/dynamic friction | **UNVERIFIED_EXTERNAL_CFG** | Inherited unmodified from `FRANKA_PANDA_CFG` / USD asset. |
| Joint offsets / biases | **NONE CONFIGURED** | No explicit joint bias set in `isaac_live_scene.py`. |
| Robot link gravity | **CONFIGURED** | `disable_gravity = True` (`isaac_live_scene.py:439`). |
| Peg rigid body gravity | **CONFIGURED (DEFAULT)** | `0.350 kg` peg attached via `FixedJoint` does **not** set `disable_gravity = True` (`isaac_live_scene.py:457–458`). |
| Articulation solver iterations | **UNVERIFIED_EXTERNAL_CFG** | Inherited from Isaac Lab / PhysX defaults (not overridden in `isaac_live_scene.py`). |
| Controller `q_ref` lag clamp | **CONFIGURED** | `±0.030 rad` (`franka_peginhole_controller.py:842`). |
| Controller accel / vel limits | **CONFIGURED** | `3.5 rad/s²` / `0.22 rad/s` (direction-preserving uniform scaling). |

*Per project integrity rules, no `FRANKA_PANDA_CFG` constants are fabricated or guessed offline.*

---

## 3. Exact Controller-to-Actuator Command Flow

```text
q_curr (measured franka.data.joint_pos[0, :7], 100 Hz)
  └─> FrankaPegInHoleController.compute_safe_action()
        ├─ computes Cartesian XY velocity command -> damped least-squares dq_raw + nullspace posture
        ├─ applies uniform acceleration & velocity scaling
        ├─ decays lag = (_q_ref - q_curr) when braking gate fires
        ├─ clamps lag to ±0.030 rad -> _q_ref = q_curr + clip(lag, -0.03, 0.03)
        ├─ q_target = clip(_q_ref + dq_cmd * 0.01, joint_lower, joint_upper)
        └─ updates _q_ref = q_target.copy()
  └─> trajectory_collector.py:1051–1053
        cmd_t = franka.data.joint_pos.clone()
        cmd_t[0, :7] = q_target
        franka.set_joint_position_target(cmd_t)   # direct target write (joints 7..8 held at current pos)
  └─> 5 × PhysX substeps (dt = 0.002 s, 500 Hz total):
        scene.write_data_to_sim() -> sim.step() -> scene.update(dt=0.002)
```

---

## 4. Key Architectural Implications for Plant Identification

1. **`q_target` IS the exact PhysX drive target** written to joints `0..6` — there is no hidden scaling or remapping in `trajectory_collector.py`.
2. **Missing torque/effort telemetry (`joint_efforts_nm: UNAVAILABLE`):** Because joint torques are not logged, **`stiffness`, `damping`, `armature`, `effort_limit`, and `friction` are not separately identifiable** from `q_current`/`q_target` alone. Only their **effective acceleration-level ratios** (`kp_eff = k_p / I_eff`, `kd_eff = k_d / I_eff`, `b_eff = tau_bias / I_eff`, `c_eff = tau_coulomb / I_eff`) can be identified.
3. **Uncompensated peg mass (`0.350 kg`):** The robot links have `disable_gravity = True`, while the rigidly attached `0.350 kg` peg does **not**. This introduces a small configuration-dependent static torque bias at joints carrying the peg moment arm (`J1–J5`), though `J0` (vertical yaw axis) and `J6` (vertical wrist roll) are unaffected by pure gravity.
4. **Live `FRANKA_PANDA_CFG` inspection:** During the next authorized live run (or image inspection), log `franka.actuators` stiffness, damping, armature, effort limits, velocity limits, and solver iteration counts once directly into the run manifest to replace `UNVERIFIED_EXTERNAL_CFG` with exact measured values.
