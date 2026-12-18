# PROBE-1 EXP-001 — Smoke-12 XY Convergence Remediation Report (Offline)

**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-exp001-smoke04-remediation`  
**Base Commit:** `2f27523` (Controller under test: `098d8db`)  
**Spend:** `$0.00` (offline remediation only; no Modal/GPU/Pilot-03/training)

---

## 1. Smoke-12 Root Cause

In `phase043-modal-smoke-12`, the geometry-gated descent safety gate held `insertion_allowed_steps = 0` and `|F| = 0.0 N` across all 50 frames. However, `XY_APPROACH` oscillated (`159.66 mm -> 11.90 mm -> 171.45 mm -> 30.60 mm`) due to:
1. Aggressive position-only command `dx_ee = clip((hole_xy - tip_xy) * 0.6, -0.005, 0.005)` (`0.50 m/s` max speed, `60 s^-1` gain) with zero velocity damping.
2. `_q_ref` posture lead up to `±0.10 rad` per joint ahead of measured `q_curr`.

---

## 2. Peg-Tip Velocity Kinematics & Damped XY Control Law

- **Rigid-Body Peg-Tip Velocity (`compute_peg_tip_velocity_w` in `isaac_live_scene.py`):**
  `v_tip_world = v_root + cross(omega_world, r_tip_world)` using `wxyz` quaternion rotation and `peg_length_m = 0.060`.
  Missing, malformed, or non-finite `peg_tip_velocity_m_s` fails closed (`FAIL_CLOSED`, `insertion_allowed = False`, `descent_gate_active = True`).
- **Causal Velocity Filter:** Exponential moving average `velocity_ema_alpha = 0.6` (configurable; `1.0` disables filtering).
- **Damped XY Control Law (`_compute_damped_xy_command` in `franka_peginhole_controller.py`):**
  - `kp_xy_s2 = 75.0 s^-2`, `kd_xy_s1 = 10.0 s^-1` (`kp_vel = kp_xy_s2 / kd_xy_s1 = 7.5 s^-1`)
  - `v_des = kp_vel * pos_err_xy - 0.35 * vel_xy` (vector-norm clamped to `xy_speed_limit_m_s = 0.22 m/s`)
  - `a_cmd = (v_des - vel_xy) / dt_s` (vector-norm clamped to `xy_acceleration_limit_m_s2 = 3.5 m/s^2`)
  - `dx_xy = v_cmd * dt_s` (vector-norm clamped to `xy_step_limit_m = 0.0025 m`)
- **Reference Posture Lag:** Tightened `_q_ref` lead from `±0.10 rad` to configurable `q_ref_lag_limit_rad = 0.03 rad`, preserving joint position/velocity/acceleration limits and DLS IK singularity rejection.

---

## 3. Offline Synthetic Second-Order Plant Comparison (`tau_v = 60 ms`)

*(Synthetic inertial control-system evaluation only; not an Isaac Sim physics validation.)*

| Scenario | Final XY Error (mm) | Max XY Error (mm) | Settling Time (s) | Peak `v_cmd` (m/s) | Peak `a_cmd` (m/s²) | Max `_q_ref` Lag (rad) |
|---|---:|---:|---:|---:|---:|---:|
| Smoke-12 nominal init (`0.3403, -0.0002`) | `0.1399` | `159.6418` | `0.96` | `0.2200` | `3.50` | `0.0` |
| Nonzero init vel (`0.15, -0.05` m/s) | `0.1520` | `158.1551` | `0.78` | `0.2200` | `3.50` | `0.0` |
| Velocity noise (`σ = 0.005 m/s`) | `0.1538` | `159.6412` | `0.96` | `0.2200` | `3.50` | `0.0` |
| `dt = 20 ms` (`125` steps) | `0.0084` | `159.2335` | `1.40` | `0.1250` | `3.50` | `0.0` |
| Y-offset (`0.45, 0.08`) | `0.1702` | `94.2815` | `0.66` | `0.2200` | `3.50` | `0.0` |

Compared with Smoke-12 live proportional control (`159.66 mm -> 11.90 mm -> 171.45 mm` overshoot, `30.60 mm` final), the damped controller achieved **zero overshoot** and `< 0.18 mm` final error across all synthetic scenarios.

---

## 4. Safety-Gate Preservation, Telemetry & Verification

- **Frozen Safety Parameters Preserved:** Coarse `0.004 m`, Fine `0.0002925 m`, Clearance `0.00045 m`, Hover `0.008 m`, Hole entrance `0.035 m`, Recovery threshold `25 N`.
- **Telemetry Added:** `peg_tip_velocity_m_s`, `xy_position_error_m`, `xy_velocity_command_m_s`, `xy_acceleration_command_m_s2`, `xy_speed_limit_m_s`, `xy_acceleration_limit_m_s2`, `q_ref_lag_max_rad`, `xy_damping_active` in `ControllerStepResult` and `collection_manifest.json` (`geometry_summary`).
- **Controller Suites:** `test_smoke12_xy_convergence.py`, `test_smoke11_controller_remediation.py`, `test_controller_direction_and_jacobian.py` -> **`27 passed in 4.00s`**.
- **Frozen GRU Hash:** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (unchanged).
- **Remaining Limitations & Next Recommendation:** Synthetic plant inertia (`60 ms` lag) approximates but does not replicate full 7-DoF PhysX joint coupling. Recommend authorizing **one** 250-step live diagnostic (`phase043-modal-smoke-13`) to verify `XY_APPROACH -> SAFE_HOVER -> FINE_ALIGNMENT -> INSERTION` in Isaac Sim before `Pilot-03`.
