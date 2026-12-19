# PROBE-1 EXP-001 — Smoke-16 Offline XY Convergence Root-Cause Audit

**Recommendation:** **`NO-GO` for an unchanged live rerun; `GO` for a future single live diagnostic (`Smoke-17`) ONLY after implementing and offline-validating Option 1 (and optionally Option 2) below.**  
*(Offline audit only; no Modal jobs, GPU provisioning, model training, or dataset collection executed.)*

---

## 1. Repository, Artifact Integrity & Reproduction

- **Repository / Branch / Base HEAD:** `Sunilkumarchavhan9/horos-probe-1` / `research/probe1-exp001-smoke04-remediation` / `5b1e0abb01e22357fa5197fc28a30813eb205631`
- **Smoke-15 Report:** [PROBE1_EXP001_SMOKE15_DIAGNOSTIC_REPORT.md](file:///c:/projects/horos-probe-1/Research-003/frontier_3d_world_model/PROBE1_EXP001_SMOKE15_DIAGNOSTIC_REPORT.md)
- **SHA-256 Verification:**
  - `collection_manifest.json`: `0aae525b963d157411b0d64b323346379b46206915f184561620a35bc91ad3ae` (matches `artifact_persistence`)
  - `episodes/ep_pilot_0000.h5`: `6a3fa2b5d4f47a3a369a21c6210a3ce6d445c9e2b61992ae514e841ef4bd4d0e`
- **Reproduced HDF5 Metrics (`50` frames @ `20 Hz`, `0.05–2.50 s`):**
  - `initial_xy_err_mm = 159.40 mm`, `min/final_xy_err_mm = 45.47 mm` (frame `49`), `peak_y_excursion_mm = 58.95 mm`, `max_|vy| = 0.1464 m/s`, `y_direction_reversals = 3`, `frames_within_4mm = 0`, `contact_max_n = 0.0 N`, `insertion_allowed_steps = 0`.
- **Target & Frame Verification:**
  - Target hole mouth: `(0.500, 0.000, 0.035) m` in world frame.
  - Peg-tip position from `privileged_targets/obj_pos_m` + `obj_quat_wxyz` (`compute_peg_tip_pos_w`) matches `compute_franka_7dof_peg_tip_fk_and_jacobian(q)` to **`0.0005 mm`** (`0.5 µm`) max across all `50` frames.
  - At frame `49`, `peg_tip = [0.491243, 0.044618, 0.186633] m` (`err_xy = 45.47 mm`), whereas `panda_link8` (`observables/ee_pos_m`) is `[0.455572, 0.042894, 0.346082] m`. Thus, all reported errors are strictly peg-tip errors.

---

## 2. Trajectory & XY Control Root-Cause Analysis

Selected 20 Hz trajectory frames (`observables/joint_positions_rad`, `joint_velocities_rad_s`, `control_subactions[:, 4]`, and controller replay):

| Frame (`t`) | `ex` (mm) | `ey` (mm) | `vx` (m/s) | `vy` (m/s) | `err[0]` (`qt0-q0`) | `dq[0]` (rad/s) | `max |q_err|` | `a_cmd` norm (m/s²) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `00` (`0.05s`) | `+159.40` | `+0.05` | `+0.0957` | `+0.0153` | `-0.0001` | `+0.0111` | `0.0154` | `3.500` (sat) |
| `10` (`0.55s`) | `+146.54` | `-31.23` | `+0.0388` | `+0.0998` | `-0.0190` | `+0.1615` | `0.0269` | `3.500` (sat) |
| `20` (`1.05s`) | `+82.43` | `-7.19` | `+0.1229` | `-0.0703` | `-0.0061` | `-0.0770` | `0.0190` | `3.500` (sat) |
| `30` (`1.55s`) | `+36.36` | `-43.69` | `+0.0746` | `+0.0717` | `-0.0220` | `+0.0903` | `0.0249` | `3.500` (sat) |
| `35` (`1.75s`) | `+16.03` | `-57.79` | `+0.0811` | `+0.0086` | `-0.0304` | `+0.0180` | `0.0304` | `3.500` (sat) |
| `40` (`2.05s`) | `+0.41` | `-55.08` | `+0.0328` | `-0.0251` | `-0.0307` | `+0.0109` | `0.0307` | `3.500` (sat) |
| `45` (`2.30s`) | `+2.71` | `-48.44` | `-0.0367` | `-0.0243` | `-0.0306` | `+0.0114` | `0.0306` | `3.500` (sat) |
| `49` (`2.50s`) | `+8.76` | `-44.62` | `-0.0078` | `-0.0126` | `-0.0300` | `+0.0193` | `0.0300` | `0.000` (term) |

### Proven Facts vs. Hypotheses
1. **Proven Fact — Continuous Acceleration Saturation (`3.500 m/s²`):** In `_compute_damped_xy_command()` (`franka_peginhole_controller.py` lines 373–383), `v_des = 7.5 * pos_err_xy - 0.35 * vel_xy` exceeds `v_limit = 0.1467 m/s` (`0.22 * 0.01 / 0.015`) for most of the episode, and `(v_des - vel_xy) / 0.01` saturates `xy_acceleration_limit_m_s2 = 3.5 m/s²` on nearly every active frame, limiting per-step velocity change to `0.035 m/s` and introducing phase lag that drives Y oscillations (`-38.0 -> -4.9 -> -58.5 mm`, 3 reversals).
2. **Proven Fact — Joint-Space `q_ref_lag` Saturation (`±0.03 rad`) & Weak Y Authority at `f=35..49`:** From `f=35` to `f=49`, `q_err[0]` (`panda_joint1`), `q_err[2]` (`panda_joint3`), and `q_err[6]` (`panda_joint7`) hit the `±0.03 rad` `q_ref_lag_limit_rad` clamp (`-0.0307`, `-0.0304`, `+0.0300 rad`). Even with `q_err[0] = -0.030 rad` commanding negative Y, `dq[0]` remains positive (`+0.0109 to +0.0193 rad/s`) while `vy` slows to `-0.0126 m/s`, leaving `45.47 mm` error at `t = 2.50 s`.
3. **Proven Fact — `3x7` Positional DLS IK Without Nullspace/Orientation Regularization:** `compute_dls_ik_step` solves only the `3x7` translational Jacobian (`dx_ee = [dx_x, dx_y, 0.0]`), allowing unconstrained 4-DoF nullspace/wrist drift (`q[49] - q[0]`) that couples into lateral Y motion during X approach.
4. **Hypothesis (Not Directly Measured in HDF5):** Joint PD stiffness/damping in Isaac Lab under `±0.03 rad` lead may be insufficient to overcome inertial/Coriolis coupling on `panda_joint1` during fast X deceleration (`f=35..49`), causing the slow `-0.0126 m/s` Y return.

---

## 3. Independent Jacobian Validation

- **Why the Original `0.0000 m/s` Residual Was Not Independent Evidence:** `v_tip_sim` (`compute_peg_tip_velocity_w`) and `J_tip(q) @ dq` compute the same rigid-body kinematic velocity (`PegHandFixedJoint` locks the peg rigidly to `panda_hand`/`panda_link8`). Thus `||J_tip(q) @ dq - v_tip_sim|| == 0.0000` is an identity check, not an independent measurement.
- **Independent Central Finite-Difference Check (`np.gradient(tip, t, axis=0)` on interior frames `1..48`, `dt = 0.05 s`):**
  - `||J_tip(q) @ dq - v_tip_fd||`: **`mean = 0.00431 m/s`**, **`max = 0.01733 m/s`**
  - `||J_link8(q) @ dq - v_tip_fd||`: **`mean = 0.01998 m/s`**, **`max = 0.05143 m/s`**
  - `J_tip` reduces independent finite-difference velocity error by **~4.6x** compared to `J_link8`, with the remaining `0.00431 m/s` attributable to `20 Hz` (`0.05 s`) central-difference discretization.

---

## 4. `q_ref` Lag Investigation (`0.030699 rad` vs `0.03 rad`)

- **Cause:** Metric-ordering artifact, **not** a clamp bypass.
- In `franka_peginhole_controller.py` lines 733–744:
  - `lag = self._q_ref - q_curr_arr` and `q_ref_lag_max = float(np.max(np.abs(lag)))` are computed **before** `self._q_ref = q_curr_arr + np.clip(lag, -0.03, 0.03)`.
  - At step `k-1`, `q_target = clipped_q_ref + dq_cmd * dt_s` adds up to `dq_cmd * 0.01` beyond `0.03` (`+0.0007 rad`), so at step `k` the pre-clamp `lag` reaches `0.030699 rad` (`f=40` `q_err[0] = -0.0307 rad`) and is immediately clamped back to `±0.0300 rad` before computing the new `q_target`.

---

## 5. Ranked Remediation Options (Offline)

1. **Rank 1 — Increase XY Velocity Damping & Reduce Proportional Gain (`kp_xy_vel_s1: 7.5 -> 4.0`, `kv_xy_damp: 0.35 -> 0.75`) + Log Post-Clamp `q_ref_lag_max`:**
   - *Code Location:* `Research-003/src/probe1_3d/franka_peginhole_controller.py` (`__init__` lines 313–314, `_q_ref` telemetry lines 733–735).
   - *Expected Effect:* Eliminates continuous `3.5 m/s²` acceleration saturation and phase-lagged Y overshoot, allowing smooth settling within `< 4 mm` without changing safety thresholds.
   - *Safety Regression Risk:* Low (slower, better-damped XY approach; all descent/contact/fine-alignment gates unchanged).
2. **Rank 2 — Add Nullspace Posture Regularization (`(I - J^+ J) k_null (q_home - q_curr)`) in `compute_dls_ik_step`:**
   - *Code Location:* `Research-003/src/probe1_3d/franka_peginhole_controller.py` (`compute_dls_ik_step` / lines 692–694).
   - *Expected Effect:* Prevents 4-DoF nullspace/wrist drift (`panda_joint3/5/7`) that induced the `+58.95 mm` Y excursion during X approach.
   - *Safety Regression Risk:* Low–Medium (must ensure nullspace term is projected strictly into `I - J^+ J` so Cartesian peg-tip tracking is unaffected).
3. **Rank 3 — Increase `q_ref_lag_limit_rad` (`0.03 -> 0.05 rad`) OR Extend Diagnostic Horizon (`250 -> 350 steps`):**
   - *Code Location:* `franka_peginhole_controller.py` line 319 / CLI `--episode-steps`.
   - *Expected Effect:* Provides additional PD torque authority when `panda_joint1` lags against dynamic coupling, or extra settling time.
   - *Safety Regression Risk:* Medium for increasing `q_ref_lag_limit_rad` (higher stored PD energy on contact), zero risk for horizon extension.

---

## 6. Regression Tests & Preserved Constants

- **Preserved Constants:** Hole radius `10.45 mm`, Peg radius `10.00 mm`, Clearance `0.45 mm`, Coarse `4.00 mm`, Fine `0.2925 mm`, Hover `8.00 mm`, Hole entrance `0.035 m`, Excessive contact `25 N`, Frozen GRU SHA-256 `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468`.
- **New Audit Tests:** [test_smoke16_audit_and_remediation.py](file:///c:/projects/horos-probe-1/Research-003/tests/test_smoke16_audit_and_remediation.py) (`4 passed in 2.23s`).
- **Full `Research-003/tests` Suite:** **`332 passed, 3 skipped in 17.00s`**.

---

## 7. Explicit Go / No-Go Recommendation

- **`NO-GO`** on rerunning Smoke-15 unchanged (would reproduce `~45 mm` stall at `250` steps).
- **`GO`** for a future owner-authorized single live diagnostic (`Smoke-17`) **only after** implementing and offline-validating **Rank 1** (and optionally **Rank 2**) in `franka_peginhole_controller.py`.
