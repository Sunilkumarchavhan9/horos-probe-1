# PROBE-1 EXP-001 — Smoke-16 Remediation Implementation & Offline Validation Report

**Recommendation:** **`BLOCKED`** *(for Smoke-17 preflight under unmodified Rank-1 gains `kp_xy_vel_s1=4.0, kv_xy_damp=0.75`)*  
*(Offline-only implementation and validation; no Modal jobs, GPU provisioning, Pilot-03, or model training executed.)*

---

## 1. Exact Source Changes & Parameter Comparison

- **Modified File:** `Research-003/src/probe1_3d/franka_peginhole_controller.py`
  1. `FrankaPegInHoleController.__init__()` (lines 313–314):
     - `kp_xy_vel_s1`: `7.5` -> `4.0` (`[1/s]`)
     - `kv_xy_damp`: `0.35` -> `0.75` (dimensionless)
  2. `compute_safe_action()` (lines 729–736):
     - Moved `q_ref_lag_max` measurement **after** `self._q_ref = q_curr_arr + np.clip(lag, -self.q_ref_lag_limit_rad, self.q_ref_lag_limit_rad)` so `q_ref_lag_max_rad` reports the actual post-clamp reference lag (`<= 0.03 rad`).
- **Preserved Constants & Thresholds:**
  - `xy_speed_limit_m_s = 0.22`, `xy_acceleration_limit_m_s2 = 3.5`, `q_ref_lag_limit_rad = 0.03`
  - Hole radius `10.45 mm`, Peg radius `10.00 mm`, Clearance `0.45 mm`, Coarse `4.00 mm`, Fine `0.2925 mm`, Hover `8.00 mm`, Hole entrance `0.035 m`, Excessive contact `25 N`
  - Frozen GRU baseline SHA-256: `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (unchanged)

---

## 2. Controlled Offline Comparison (`250` steps @ `100 Hz`, `tau_v = 60 ms`)

Comparison between Baseline (`kp=7.5, kv=0.35`) and Rank-1 (`kp=4.0, kv=0.75`) across 7 initial/perturbation scenarios (`run_offline_rollout` in `Research-003/tests/test_smoke16_remediation.py`):

| Scenario | Config | Init (mm) | Final (mm) | Peak Y (mm) | `t_4mm` (s) | `t_fine` (s) | Accel Sat (s) | Max Lag (rad) | Mean `v_err` (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal (Smoke-13/15) | Base | `159.40` | `0.000` | `0.000` | `1.29` | `1.61` | `0.37` | `0.0300` | `0.0070` |
| Nominal (Smoke-13/15) | Rank-1 | `159.40` | `0.988` | `0.000` | `1.92` | `None` | `0.22` | `0.0300` | `0.0070` |
| Lateral `+80 mm` | Base | `144.22` | `0.000` | `79.968` | `1.18` | `1.51` | `0.37` | `0.0300` | `0.0070` |
| Lateral `+80 mm` | Rank-1 | `144.22` | `0.767` | `79.968` | `1.82` | `None` | `0.22` | `0.0300` | `0.0070` |
| Diagonal `-90 mm` | Base | `120.42` | `0.000` | `89.956` | `1.02` | `1.35` | `0.37` | `0.0300` | `0.0070` |
| Diagonal `-90 mm` | Rank-1 | `120.42` | `0.516` | `89.956` | `1.65` | `None` | `0.22` | `0.0300` | `0.0070` |
| Near-target `19 mm` | Base | `19.21` | `0.000` | `11.964` | `0.31` | `0.65` | `0.12` | `0.0300` | `0.0035` |
| Near-target `19 mm` | Rank-1 | `19.21` | `0.048` | `11.964` | `0.68` | `1.75` | `0.05` | `0.0300` | `0.0018` |
| Init `vy=+0.10 m/s` | Base | `159.40` | `0.000` | `15.026` | `1.33` | `1.66` | `0.44` | `0.0300` | `0.0080` |
| Init `vy=+0.10 m/s` | Rank-1 | `159.40` | `1.103` | `14.312` | `1.97` | `None` | `0.30` | `0.0300` | `0.0079` |
| Sensor noise | Base | `130.00` | `0.022` | `49.967` | `1.07` | `1.86` | `0.38` | `0.0300` | `0.0129` |
| Sensor noise | Rank-1 | `130.00` | `0.626` | `49.968` | `1.73` | `None` | `0.22` | `0.0300` | `0.0101` |
| Impulse `dy=+0.08 m/s` | Base | `89.44` | `0.000` | `39.974` | `1.06` | `1.41` | `0.56` | `0.0300` | `0.0097` |
| Impulse `dy=+0.08 m/s` | Rank-1 | `89.44` | `0.265` | `39.974` | `1.38` | `None` | `0.37` | `0.0300` | `0.0087` |

---

## 3. Joint-Reference Lag Telemetry & Safety Regression Results

- **Post-Clamp `q_ref_lag_max_rad` Verification:** Verified in `test_post_clamp_q_ref_lag_never_exceeds_limit` (`Research-003/tests/test_smoke16_remediation.py`): even with artificial `+0.015 rad` pre-clamp overshoot injected every 5 steps, reported `q_ref_lag_max_rad <= 0.03 + 1e-6`.
- **Safety & Fail-Closed Tests (`test_smoke16_remediation.py` + `test_smoke16_audit_and_remediation.py`):** **`8 passed in 3.36s`** (covers NaN velocity rejection, invalid Jacobian rejection, `SAFE_HOVER`/`FINE_ALIGNMENT` boundaries, invalid contact sensor blocking insertion, and preserved thresholds).
- **Full `Research-003/tests` Suite:** **`3 failed, 333 passed, 3 skipped in 19.70s`**.
  - Failing tests (all due to slower fine-alignment convergence under `kp=4.0, kv=0.75`):
    1. `test_smoke11_controller_remediation.py::test_10_deterministic_250_step_sequence_aligns_before_descent` (`INSERTION` not reached within 250 steps)
    2. `test_smoke12_xy_convergence.py::test_05_near_target_motion_settles_without_oscillation` (`final_err = 0.868 mm > 0.2925 mm` after `0.40 s`)
    3. `test_smoke12_xy_convergence.py::test_synthetic_second_order_plant_sustained_settling_and_bounded_overshoot` (`final_xy_err_mm = 0.7698 mm > 0.2925 mm` at `2.50 s`)

---

## 4. Remaining Limitations & Why Rank-1 Alone Is `BLOCKED`

1. **Mathematical Bandwidth Drop:** In `v_des = kp * e - kv * v`, steady-state tracking follows `v = (kp / (1 + kv)) * e`. Lowering `kp` (`7.5 -> 4.0`) while raising `kv` (`0.35 -> 0.75`) reduces the effective position-to-velocity gain from **`5.56 s^-1` to `2.29 s^-1`**, preventing convergence below the **`0.2925 mm`** fine-alignment threshold within `250` steps (`0.52–1.10 mm` final error).
2. **Justification for Separate Nullspace / Gain-Scheduling Experiment:**
   - The Smoke-15 HDF5 replay (`test_smoke16_audit_and_remediation.py`) showed that `kp=7.5, kv=0.35` already converges on an ideal 2D XY plant, whereas the physical 7-DoF Isaac Sim failure was driven by **3×7 positional IK nullspace/wrist drift (`panda_joint3/5/7`)** and **`q_ref_lag` saturation on `panda_joint1`** (`-0.0307 rad`).
   - A separate experiment (e.g., Rank-2 nullspace posture regularization `(I - J^+ J) k_null (q_home - q_curr)` or distance-scheduled damping that keeps high bandwidth near `<= 4 mm`) is needed before proceeding to Smoke-17.
