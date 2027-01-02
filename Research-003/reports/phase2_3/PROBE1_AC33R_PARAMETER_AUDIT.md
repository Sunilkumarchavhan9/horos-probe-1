# HOROS PROBE-1 — AC.33R Parameter Audit (14 AC.32S Parameters)

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_DECISIONS`** *(zero parameters approved)*

## Independent Hidden-Default Finding (REAL DEFECT)
- **Config layer (PASS):** Both `phase23ac32s_contact_touch_candidate_01.json` and `phase23ac33_contact_touch_review_01.json` store all 14 parameters as `null`, and `validate_ac33_review_config()` rejects all 14 fail-closed.
- **Python constructor layer (DEFECT `AC33R-D1`):** `FrankaContactTouchDiagnosticAC32S.__init__()` still defines **hard-coded numerical defaults** (e.g., `contact_force_threshold_n=0.5`, `abort_force_threshold_n=25.0`, `descent_velocity_m_s=0.01`, `max_descent_velocity_m_s=0.02`, `descent_acceleration_limit_m_s2=0.10`, `max_below_rim_m=0.0`). Calling the class directly without going through `validate_ac33_review_config()` silently bypasses the `null` config gate.

## Complete 14-Parameter Audit Table
| # | Parameter | Config State | Constructor Default | Unit | Null Fails Closed (Config) | Hidden Default (Class) | Owner Approval |
|---:|---|---|---|---|---|---|---|
| 1 | `contact_force_threshold_n` | `null` | `0.5` | `N` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 2 | `abort_force_threshold_n` | `null` | `25.0` | `N` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 3 | `descent_velocity_m_s` | `null` | `0.01` | `m/s` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 4 | `max_descent_velocity_m_s` | `null` | `0.02` | `m/s` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 5 | `descent_acceleration_limit_m_s2` | `null` | `0.10` | `m/s^2` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 6 | `descent_step_limit_m` | `null` | `0.0010` | `m` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 7 | `max_descent_duration_s` | `null` | `1.5` | `s` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 8 | `max_descent_steps` | `null` | `1000` | `steps` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 9 | `contact_hold_duration_s` | `null` | `0.05` | `s` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 10 | `retract_velocity_m_s` | `null` | `0.02` | `m/s` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 11 | `retract_clearance_m` | `null` | `0.008` | `m` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 12 | `max_below_rim_m` | `null` | `0.0` | `m` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 13 | `descent_requires_fine_alignment` | `null` | `false` | `bool` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
| 14 | `max_dt_jump_ratio` | `null` | `2.0` | `ratio` | YES | **YES (`AC33R-D1`)** | `REQUIRES_ENGINEERING_APPROVAL` |
