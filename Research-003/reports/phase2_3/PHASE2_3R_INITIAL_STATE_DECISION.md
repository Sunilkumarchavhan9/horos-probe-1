# HOROS PROBE-1 — Phase 2.3R Deterministic Franka Initial-State Decision

**Date:** 2026-12-28  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Base HEAD:** `ced657fd31e83048dd8f31336ddcf6a20f41aaae`  
**Target Episode:** `p16_nominal_approach_00` (`plan_sha256`: `e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1`)  
**Pinned Smoke-25 Controller:** `e6fe623991d75dbd87630bd0a3560fccd5a14315` (unmodified)  
**Authorization State:** `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `approve_remote_artifact_write=False`

---

## 1. Exact Joint-by-Joint Audit (Phase 2.3O Live Telemetry vs. `FRANKA_HOME_Q_RAD`)

Source: `phase23o-ctrl-smoke-01` (`fc-01MAY3WQ3Z7ESGZ8TW5EK8BHH0`) `pre_action_state`, immediately after `sim_ctx.reset()`, compared against `FRANKA_HOME_Q_RAD` (`franka_peginhole_controller.py`) and official Franka Emika Panda arm limits:

| Index | Joint Name | `FRANKA_HOME_Q_RAD` (rad) | Phase 2.3O Spawn `q` (rad) | Official `[lower, upper]` (rad) | Spawn `q` Valid? | Phase 2.3O Spawn `dq` (rad/s) | Vel Limit (rad/s) | Spawn `dq` Valid? |
|---:|---|---:|---:|---|:---:|---:|---:|:---:|
| 0 | `panda_joint1` | 0.000 | +0.000765 | `[-2.8973, +2.8973]` | Yes | -0.017371 | 2.175 | Yes |
| 1 | `panda_joint2` | -0.569 | -0.005239 | `[-1.7628, +1.7628]` | Yes | -1.100286 | 2.175 | Yes |
| 2 | `panda_joint3` | 0.000 | +0.000913 | `[-2.8973, +2.8973]` | Yes | +0.043140 | 2.175 | Yes |
| **3** | **`panda_joint4`** | **-2.810** | **-0.010631** | **`[-3.0718, -0.0698]`** | **NO (+0.0592 above upper!)** | **-2.112543** | **2.175** | Yes (margin 0.062) |
| **4** | **`panda_joint5`** | **0.000** | **-0.012685** | **`[-2.8973, +2.8973]`** | Yes | **-3.241682** | **2.610** | **NO (-0.6317 over!)** |
| 5 | `panda_joint6` | +2.241 | +0.010228 | `[-0.0175, +3.7525]` | Yes | +1.673161 | 2.610 | Yes |
| **6** | **`panda_joint7`** | **+0.785** | **+0.010451** | **`[-2.8973, +2.8973]`** | Yes | **+2.605877** | **2.610** | Yes (margin 0.004) |

**Exact indexing clarification:**
- 0-indexed **J3** (`panda_joint4`, 4th joint): `dq = -2.112543 rad/s`, `q = -0.010631 rad` (out of joint position limit!).
- 0-indexed **J4** (`panda_joint5`, 5th joint): `dq = -3.241682 rad/s` (exceeds `2.610 rad/s` velocity limit by `0.6317 rad/s`).
- 0-indexed **J6** (`panda_joint7`, 7th joint): `dq = +2.605877 rad/s` (0.0041 rad/s below `2.610 rad/s`).

**Root cause:**
1. `isaac_live_scene.py` line 435 uses `FRANKA_PANDA_CFG.replace(prim_path=spec.robot_prim_path)` without overriding `init_state.joint_pos` / `init_state.joint_vel` to `FRANKA_HOME_Q_RAD` / zeros.
2. `phase21_episode_collector.py` `reset_episode()` only calls `self._sim_ctx.reset()` and never calls `write_joint_state_to_sim()`.
3. `run_phase03g_qualification.py` and `run_phase043_collection.py` also contain zero `write_joint_state_to_sim()` calls.
4. Because the robot spawns near `q = 0`, `panda_joint4` starts **outside** its upper limit (`-0.0106 > -0.0698 rad`), causing PhysX to generate a violent startup impulse during `sim_ctx.reset()`.

---

## 2. Canonical Manifest Specification Matrix

| Parameter | Specified in `pilot_plan_manifest.json`? | Value / Source |
|---|---|---|
| Initial arm joint positions `q` | **No** (unspecified in manifest) | Defined in controller module as `FRANKA_HOME_Q_RAD = [0.0, -0.569, 0.0, -2.810, 0.0, 2.241, 0.785]` |
| Initial joint velocities `dq` | **No** (unspecified in manifest) | Physically expected to be `[0.0] * 7` for a quasi-static peg-in-hole approach |
| Initial end-effector pose | **No** (derived from `q`) | Nominal home posture above `(0.50, 0.0)` |
| Initial peg pose | Scene spec | `PegRigidBodySpec.init_pos_xyz = (0.50, 0.0, 0.120)` |
| Hole offset XY | **Yes** | `hole_offset_xy_m = [-0.00359, 0.0144]` (center `(0.49641, 0.0144, 0.035)`) |
| Initial contact state | **No** | Observed `[0.0, 0.0, 0.0] N` (non-contact hover) |
| Seed | **Yes** | `3402026` |
| Horizon / rates | **Yes** | `400` steps @ `100 Hz`, physics `500 Hz` (`dt=0.002s`, `decimation=5`), obs `20 Hz` (`80` frames) |

---

## 3. Strategy Comparison

| Strategy | Summary | Pros | Cons / Risks |
|---|---|---|---|
| **A — Preserve spawn state** | Keep raw `FRANKA_PANDA_CFG` spawn (`q ≈ 0`) and `sim_ctx.reset()` | Zero code change | Scientifically invalid start: J3 starts **above** its upper limit (`-0.0106 > -0.0698 rad`), J4 starts at **`-3.2417 rad/s`** (24% over limit), violates physics plausibility for model training |
| **B — Explicit deterministic home state (RECOMMENDED)** | Initialize 9-DoF articulation to `FRANKA_HOME_Q_RAD` (arm) + `(0.04, 0.04)` (fingers, open) and `dq = 0` via `write_joint_state_to_sim()`, then read back & validate before step 0 | Every joint comfortably inside limits, zero startup velocity impulse, 100% deterministic and reproducible, matches controller's documented home pose | Explicit **versioned protocol change** (`initial_state_contract_v1.0`) vs. historical un-initialized `sim_ctx.reset()` runs; requires owner sign-off before live run |
| **C — Canonical task-specific initial state** | Use another task-specific state from manifest | Exact if one existed | Not applicable: `pilot_plan_manifest.json` specifies no alternate initial `q`/`dq` |

---

## 4. Scientific Decision & Protocol Versioning

- **Recommended strategy:** **Strategy B — `EXPLICIT_HOME_ZERO_VEL`**, versioned as **`probe1_initial_state_contract_v1.0`**.
- **Protocol impact:** Explicitly documented as a **new initial-state contract** because historical Smoke-22/24/26 and Phase 2.3O runs did not call `write_joint_state_to_sim()`. It does **not** alter `pilot_plan_manifest.json`, the pinned Smoke-25 controller (`e6fe623991d75dbd87630bd0a3560fccd5a14315`), actuator limits, or `Research-002`.
- **Gate status:** Live execution of `p16_nominal_approach_00` remains **disabled** pending explicit owner approval of: (1) Strategy B (`initial_state_contract_v1.0`), (2) paid GPU execution, (3) single-episode execution, and (4) remote artifact persistence.
