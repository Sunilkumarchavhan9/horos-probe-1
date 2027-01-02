# HOROS PROBE-1 — AC.33 Owner Decision Register

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_REVIEW`** *(all 14 parameters remain `null` / `REQUIRES_ENGINEERING_APPROVAL`)*

## Decision Categories

### Category A — Supported by Existing Evidence (Still Require Owner Sign-Off)
| Parameter | Unit | Evidence | Status |
|---|---|---|---|
| `max_below_rim_m` | `m` | `HoleFixture` rim verified at `z = 0.035 m`; `0.0 m` prevents deep penetration | `REQUIRES_ENGINEERING_APPROVAL` |
| `retract_clearance_m` | `m` | Matches V2.1 `fine_hover_clearance_m` (`0.008 m` above rim, `z = 0.043 m`) | `REQUIRES_ENGINEERING_APPROVAL` |
| `descent_requires_fine_alignment` | `bool` | `false` enables rim touch within `4.0 mm` coarse gate to validate `force_matrix_w` | `REQUIRES_ENGINEERING_APPROVAL` |
| `max_dt_jump_ratio` | `ratio` | Authoritative timing is fixed `0.01 s` (`100 Hz`); guards against stalled-frame jumps | `REQUIRES_ENGINEERING_APPROVAL` |

### Category B — Requiring Additional Engineering Investigation / Evidence
| Parameter | Unit | Missing Evidence | Status |
|---|---|---|---|
| `contact_force_threshold_n` | `N` | Contact sensor noise floor **under load** unmeasured (AC.31 saw `0.0 N` in free air) | `REQUIRES_ENGINEERING_APPROVAL` |
| `abort_force_threshold_n` | `N` | AC.8 owner threshold remains `None`; rigid-body rim spikes reached `38–497 N` in `ep01` | `REQUIRES_ENGINEERING_APPROVAL` |
| `descent_velocity_m_s` | `m/s` | No live contact-force vs speed curve below `0.023 m/s` (`ep01` minimum impact) | `REQUIRES_ENGINEERING_APPROVAL` |
| `max_descent_velocity_m_s` | `m/s` | Same as above — must cap physical approach speed below high-impact regime | `REQUIRES_ENGINEERING_APPROVAL` |
| `descent_acceleration_limit_m_s2` | `m/s^2` | Ramp smoothness under live PD servo tracking not yet characterized | `REQUIRES_ENGINEERING_APPROVAL` |

### Category C — Coupled Timing & Envelope Decisions (Blocking Live Execution)
| Parameter | Unit | Coupling / Safety Note | Status |
|---|---|---|---|
| `descent_step_limit_m` | `m` | Hard per-update displacement cap independent of `control_dt_s` | `REQUIRES_ENGINEERING_APPROVAL` |
| `max_descent_duration_s` | `s` | Must cover `0.008 m` fine-hover-to-rim travel at approved `descent_velocity_m_s` + margin | `REQUIRES_ENGINEERING_APPROVAL` |
| `max_descent_steps` | `steps` | Secondary step cap matching `ceil(max_descent_duration_s * 100 Hz)` | `REQUIRES_ENGINEERING_APPROVAL` |
| `contact_hold_duration_s` | `s` | Dwell duration for multi-substep `500 Hz` loaded capture (`0.05 s = 25 substeps`) | `REQUIRES_ENGINEERING_APPROVAL` |
| `retract_velocity_m_s` | `m/s` | Physical vertical retraction speed after hold/timeout | `REQUIRES_ENGINEERING_APPROVAL` |
