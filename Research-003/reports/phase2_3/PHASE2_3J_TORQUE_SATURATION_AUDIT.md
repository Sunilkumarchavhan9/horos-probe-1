# HOROS PROBE-1 — Phase 2.3J Live Torque Saturation Audit

## Observed Values (Phase 2.3I, Step 25, `t = 50 ms`)
| Joint | Effort Limit (Nm) | Applied Torque (Nm) | Computed Torque (Nm) | Saturated |
|---|---:|---:|---:|---|
| `panda_joint1` | 87.0 | `1.619` | `1.619` | No |
| `panda_joint2` | 87.0 | `2.292` | `2.292` | No |
| `panda_joint3` | 87.0 | `-6.612` | `-6.612` | No |
| `panda_joint4` | 87.0 | `3.947` | `3.947` | No |
| `panda_joint5` | 12.0 | **`12.000`** | **`21.494`** | **Yes** |
| `panda_joint6` | 12.0 | **`-12.000`** | **`-12.279`** | **Yes** |
| `panda_joint7` | 12.0 | **`-12.000`** | **`-20.467`** | **Yes** |

## Findings
1. **Telemetry extraction & joint ordering are accurate:** `applied_torque_nm` matches `computed_torque_nm` verbatim on unsaturated joints 0–3, and cleanly clamps at exact `±12.0 Nm` on forearm joints 4–6 (matching `FRANKA_PANDA_CFG.actuators["panda_forearm"].effort_limit = [12.0, 12.0, 12.0]`).
2. **Physical mechanism:** `ImplicitActuator` computes `tau_computed = kp * (q_target - q) + kd * (0 - dq)` with `kp=80.0`, `kd=4.0`, `armature=0.0`, and clamps `tau_applied = clip(tau_computed, -effort_limit, +effort_limit)`. During the near-zero spawn hold, forearm velocities reached `dq[4] = -2.641 rad/s` and `dq[6] = +2.604 rad/s` (near `velocity_limit = 2.61 rad/s`), pushing `tau_computed` past `±12 Nm`.
3. **Why forearm saturated first:** `panda_forearm` has a `7.25×` lower effort limit (`12 Nm`) than `panda_shoulder` (`87 Nm`) with the same `kp=80, kd=4` gains and `armature=0.0`.
4. **No silent edits made:** Actuator limits, Franka config, and Smoke-25 controller remain untouched. This finding informs future episode-collection initialization (ensuring calm initial velocities and verifying whether `FRANKA_HOME_Q_RAD` should be set before neutral holds).
