# HOROS PROBE-1 — AC.37P1 Parameter Decision Matrix

**Date:** 2027-01-02  
**Status:** **0 / 14 APPROVED** *(all remain `null`; zero implicit defaults; `AC33R-D1` enforced)*

| # | Parameter | Unit | Current | Blocks First Contact? | Recommendation / Remaining Uncertainty | Status |
|---|---|---|---|---|---|---|
| 1 | `contact_force_threshold_n` | `N` | `null` | **YES** | Under-load noise floor untested | `REQUIRES_ENGINEERING_APPROVAL` |
| 2 | `abort_force_threshold_n` | `N` | `null` | **YES** | Cannot infer from `496.85 N` spike | `REQUIRES_ENGINEERING_APPROVAL` |
| 3 | `descent_velocity_m_s` | `m/s` | `null` | **YES** | Choose conservatively; lower velocity strongly reduces impact spike | `REQUIRES_ENGINEERING_APPROVAL` |
| 4 | `max_descent_velocity_m_s` | `m/s` | `null` | **YES** | Structural upper clamp `>= descent_velocity_m_s` | `REQUIRES_ENGINEERING_APPROVAL` |
| 5 | `descent_acceleration_limit_m_s2` | `m/s^2` | `null` | **YES** | Smooths descent onset | `REQUIRES_ENGINEERING_APPROVAL` |
| 6 | `descent_step_limit_m` | `m` | `null` | **YES** | Hard per-tick cap independent of `dt` | `REQUIRES_ENGINEERING_APPROVAL` |
| 7 | `max_descent_duration_s` | `s` | `null` | **YES** | Primary time-based timeout | `REQUIRES_ENGINEERING_APPROVAL` |
| 8 | `max_descent_steps` | `steps` | `null` | **YES** | Secondary step cap at `100 Hz` | `REQUIRES_ENGINEERING_APPROVAL` |
| 9 | `contact_hold_duration_s` | `s` | `null` | **YES** | Dwell to collect steady `500 Hz` load | `REQUIRES_ENGINEERING_APPROVAL` |
| 10 | `retract_velocity_m_s` | `m/s` | `null` | **YES** | Controlled upward retraction speed | `REQUIRES_ENGINEERING_APPROVAL` |
| 11 | `retract_clearance_m` | `m` | `null` | **YES** | Anchor to rim `z = 0.035 m` | `REQUIRES_ENGINEERING_APPROVAL` |
| 12 | `max_below_rim_m` | `m` | `null` | **YES** | Anchor to rim `z = 0.035 m` / `0.45 mm` clearance | `REQUIRES_ENGINEERING_APPROVAL` |
| 13 | `descent_requires_fine_alignment` | `bool` | `null` | **YES** | Recommended policy: `true` (note AC.31 `0.865 mm` > `0.2925 mm`!) | `REQUIRES_ENGINEERING_APPROVAL` |
| 14 | `max_dt_jump_ratio` | `ratio` | `null` | **YES** | Anchor to `dt = 0.010 s` (`> 1.0`) | `REQUIRES_ENGINEERING_APPROVAL` |
