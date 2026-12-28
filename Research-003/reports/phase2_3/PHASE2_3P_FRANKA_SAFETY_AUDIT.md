# HOROS PROBE-1 — Phase 2.3P Franka Actuator Safety & Telemetry Audit

**Date:** 2026-12-28  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Base HEAD:** `2b165766abb9be4e3deca46d1c46f896c3fb339a`  
**Source Evidence:** Phase 2.3O live controller smoke test (`phase23o-ctrl-smoke-01`, `fc-01MAY3WQ3Z7ESGZ8TW5EK8BHH0`)  
**Pinned Smoke-25 Controller:** `e6fe623991d75dbd87630bd0a3560fccd5a14315` (unmodified)  
**Authorization State:** `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `approve_remote_artifact_write=False`

---

## 1. Observed Live `FRANKA_PANDA_CFG` Actuator & Solver Configuration

From the Phase 2.3O live Modal L40S run (`actuator_config_snapshot`, schema `probe1_actuator_telemetry_v1.1`):

| Group | Joints | Type | Stiffness (Nm/rad) | Damping (Nm·s/rad) | Armature | Effort Limit (Nm) | Velocity Limit (rad/s) |
|---|---|---|---:|---:|---:|---:|---:|
| `panda_shoulder` | J0, J1, J2, J3 (`panda_joint1..4`) | `ImplicitActuator` | 80.0 | 4.0 | 0.0 | **87.0** | **2.175** |
| `panda_forearm` | J4, J5, J6 (`panda_joint5..7`) | `ImplicitActuator` | 80.0 | 4.0 | 0.0 | **12.0** | **2.610** |
| `panda_hand` | Finger 1, 2 (`panda_finger_joint1..2`) | `ImplicitActuator` | 2000.0 | 100.0 | 0.0 | **200.0** | **0.200** |

Solver settings:
- `solver_position_iteration_count`: `8`
- `solver_velocity_iteration_count`: `0`
- `enabled_self_collisions`: `true`
- `disable_gravity`: `true`
- `physics_dt_s`: `0.002` (500 Hz)
- `decimation`: `5` (100 Hz control)

---

## 2. Joint-by-Joint Audit of Phase 2.3O Live Post-Action Telemetry (Step 5, `t = 10 ms`)

| Joint | `q_post` (rad) | `dq_post` (rad/s) | Vel Limit (rad/s) | Vel Margin (rad/s) | Vel Ratio | `applied_torque` (Nm) | `computed_torque` (Nm) | Effort Limit (Nm) | Applied Margin (Nm) | Saturated? | Computed > Limit? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| J0 (`panda_joint1`) | -0.000540 | -0.183000 | 2.175 | 1.992000 | 0.084 | 0.6834 | 0.6834 | 87.0 | 86.3166 | No | No |
| J1 (`panda_joint2`) | -0.018052 | -1.056620 | 2.175 | 1.118380 | 0.486 | 5.0682 | 5.0682 | 87.0 | 81.9318 | No | No |
| J2 (`panda_joint3`) | 0.002859 | 0.248572 | 2.175 | 1.926428 | 0.114 | -0.8838 | -0.8838 | 87.0 | 86.1162 | No | No |
| J3 (`panda_joint4`) | -0.036996 | **-2.176370** | **2.175** | **-0.001370** | **1.001** | 5.6731 | 5.6731 | 87.0 | 81.3269 | No | No |
| J4 (`panda_joint5`) | -0.037330 | -2.610004 | **2.610** | **-0.000004** | **1.000** | **12.0000** | **12.0321** | **12.0** | **0.0000** | **Yes** | **Yes (+0.0321 Nm)** |
| J5 (`panda_joint6`) | 0.035786 | 1.020978 | 2.610 | 1.589022 | 0.391 | -6.4901 | -6.4901 | 12.0 | 5.5099 | No | No |
| J6 (`panda_joint7`) | 0.036559 | 0.353827 | 2.610 | 2.256173 | 0.136 | -2.9956 | -2.9956 | 12.0 | 9.0044 | No | No |

---

## 3. Findings & Root-Cause Interpretation

1. **Torque clipping behavior (J4):**
   - PhysX/Isaac Lab `ImplicitActuator` computed `12.0321 Nm` on `panda_joint5` (J4) and clipped `applied_torque` cleanly to exactly `12.0000 Nm` (`effort_limit = 12.0 Nm`).
   - This confirms `applied_torque_nm` reflects the clipped actuator output while `computed_torque_nm` reflects the unclipped PD request.
2. **Existing `torque_limit_violation` flag defect:**
   - In `phase21_episode_collector.py`, `torque_limit_violation` is currently hardcoded to `False`.
   - It does **not** distinguish between:
     - `applied_torque_at_limit` (normal actuator saturation / clipping),
     - `computed_torque_exceeds_limit` (PD demand exceeding motor limit), and
     - an actual unclipped applied-limit violation (`|applied_torque| > effort_limit`).
   - Phase 2.3P adds explicit per-joint telemetry fields in `phase23p_single_episode_collector.py` using the exact live `FRANKA_PANDA_CFG` limits without modifying `phase21_episode_collector.py` or inventing arbitrary tolerances.
3. **Initial velocity transient (J3 & J4):**
   - Pre-action state after `sim_ctx.reset()` already exhibited high angular velocities (`dq_rad_s` of `-2.1125` on J3, `-3.2417` on J4, and `+2.6059` on J6) because `reset()` does not settle the joint state to zero velocity at the Franka home configuration (`FRANKA_HOME_Q_RAD`).
   - At step 5, J3 was at `-2.176370 rad/s` (`0.001370 rad/s` above `2.175 rad/s` nominal limit) and J4 was at `-2.610004 rad/s` (`0.000004 rad/s` above `2.610 rad/s` nominal limit).
   - **Important:** PhysX/Isaac Lab enforces joint velocity limits as soft/implicit solver constraints (`solver_velocity_iteration_count = 0`, `armature = 0.0`), so sub-milliradian/s overshoots (`1.37e-3` and `4e-6 rad/s`) can occur in raw float32 readbacks right after reset.
4. **Safety classification for `p16_nominal_approach_00`:**
   - No unclipped applied-torque limit violation occurred (`max(|applied| - limit) = 0.0 Nm`).
   - **Genuine open risk flagged before 400-step live collection:** Because `sim_ctx.reset()` leaves large initial velocities (`dq[4] = -3.24 rad/s`) near the nominal velocity limit, a hard abort on `|dq| > velocity_limit` with zero tolerance will likely abort at step 0, whereas running without recording velocity proximity would hide the transient.
   - **Resolution in Phase 2.3P (no invented thresholds):**
     - `compute_actuator_limit_telemetry()` records exact signed margins (`effort_limit - |applied|`, `velocity_limit - |dq|`, `|dq| / velocity_limit`, and joint position margins) using only the real `FRANKA_PANDA_CFG` limits.
     - Actuator saturation (`|applied| >= effort_limit`) and computed-torque exceedance (`|computed| > effort_limit`) are explicitly reported as telemetry and **not** misrepresented as `torque_limit_violation = True`.
     - Actual `torque_limit_violation` is strictly `|applied| > effort_limit` (using the hardware limit itself — zero invented margin).
     - Before running the live 400-step episode, the owner should explicitly confirm whether to keep the existing `sim_ctx.reset()` initial state (faithful to historical Smoke-22/24/26) or investigate the reset-velocity transient separately.

---

## 4. Boundaries Preserved
- No actuator limits were increased.
- No invented tolerances or safety thresholds were added.
- The pinned Smoke-25 controller (`e6fe623991d75dbd87630bd0a3560fccd5a14315`) was **not** modified.
- `Research-002` and `horoslab` were **not** modified.
