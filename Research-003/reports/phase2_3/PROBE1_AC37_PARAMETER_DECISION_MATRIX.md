# HOROS PROBE-1 — AC.37 Parameter Decision Matrix (14/14 Unapproved)

**Date:** 2027-01-02  
**Status:** **0 / 14 APPROVED** *(all remain `null`; no values invented)*

| # | Parameter | Unit | Current | Blocks First Contact? | Safety / Decision Basis | Approval |
|---|---|---|---|---|---|---|
| 1 | `contact_force_threshold_n` | `N` | `null` | **YES** | Live under-load noise floor untested | `UNAPPROVED` |
| 2 | `abort_force_threshold_n` | `N` | `null` | **YES** | `ep01` `496.85 N` is **not** a safe limit | `UNAPPROVED` |
| 3 | `descent_velocity_m_s` | `m/s` | `null` | **YES** | `ep01` `-0.0989 m/s → 496.85 N` vs `-0.0229 m/s → 38.34 N` | `UNAPPROVED` |
| 4 | `max_descent_velocity_m_s` | `m/s` | `null` | **YES** | Upper clamp on descent speed | `UNAPPROVED` |
| 5 | `descent_acceleration_limit_m_s2` | `m/s^2` | `null` | **YES** | Smooths contact onset ramp | `UNAPPROVED` |
| 6 | `descent_step_limit_m` | `m` | `null` | **YES** | Hard per-tick displacement cap | `UNAPPROVED` |
| 7 | `max_descent_duration_s` | `s` | `null` | **YES** | Time-based descent timeout | `UNAPPROVED` |
| 8 | `max_descent_steps` | `steps` | `null` | **YES** | Secondary step-count cap | `UNAPPROVED` |
| 9 | `contact_hold_duration_s` | `s` | `null` | **YES** | Time-based dwell after contact | `UNAPPROVED` |
| 10 | `retract_velocity_m_s` | `m/s` | `null` | **YES** | Safe upward retraction speed | `UNAPPROVED` |
| 11 | `retract_clearance_m` | `m` | `null` | **YES** | Post-touch clearance above `z = 0.035 m` rim | `UNAPPROVED` |
| 12 | `max_below_rim_m` | `m` | `null` | **YES** | Max allowed penetration below `z = 0.035 m` | `UNAPPROVED` |
| 13 | `descent_requires_fine_alignment` | `bool` | `null` | **YES** | Gates descent on radial alignment (`min 0.865 mm`) | `UNAPPROVED` |
| 14 | `max_dt_jump_ratio` | `ratio` | `null` | **YES** | Rejects `dt` spikes away from `0.010 s` | `UNAPPROVED` |
