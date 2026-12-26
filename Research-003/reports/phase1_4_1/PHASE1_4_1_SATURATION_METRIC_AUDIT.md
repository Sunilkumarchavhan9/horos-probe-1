# HOROS PROBE-1 — Phase 1.4.1 Saturation Metric Audit

Historically, `sat_true_j0_j2_j6` was loosely labeled "saturation". This audit separates the three distinct physical quantities:

| Run | 1. Controller `q_ref` Clamp Occupancy (`q_ref_lag_max_rad >= 0.0299`) | 2. Target-Tracking Error Occupancy (`\|q_target - q_current\| >= 0.0299 rad`) `[J0, J2, J6]` | 3. Actuator Torque Saturation (`applied_torque` clipped at `effort_limit`) |
| --- | ---: | --- | :---: |
| **Smoke-22** | `232 / 400` | `[225, 205, 139]` | **`UNAVAILABLE`** (no torque logged) |
| **Smoke-24** | `30 / 400` | `[21, 23, 0]` | **`UNAVAILABLE`** (no torque logged) |
| **Smoke-26** | `273 / 400` | `[261, 133, 261]` | **`UNAVAILABLE`** (no torque logged) |

**Rule going forward:** Do **not** call tracking-error threshold occupancy "actuator torque saturation". Live torque saturation requires `applied_joint_efforts_nm` from `live_actuator_telemetry.py` (`v1.1`).
