# HOROS PROBE-1 — AC.34 Engineering Parameter Decision Register

**Date:** 2027-01-02  
**Source Config:** `Research-003/configs/phase23ac32s_contact_touch_candidate_01.json` (SHA-256: `D045EC27498082B9F5FED0A2AC3B8107272148C270E91B425685761F4011BC16`)  
**Approval Status:** **0 / 14 APPROVED** *(all remain `null` and fail-closed under `AC33R-D1`)*

| # | Parameter | Unit | Current Value | Category | Evidence / Decision Basis | Safety Consequence | Approval Status |
|---|---|---|---|---|---|---|---|
| 1 | `contact_force_threshold_n` | `N` | `null` | Needs extra evidence / owner value | Live under-load noise floor untested | Too low: false contact; too high: missed touch | `UNAPPROVED` |
| 2 | `abort_force_threshold_n` | `N` | `null` | Needs extra evidence / owner value | Historical `ep01` `496.85 N` spike is **not** a safe limit | Too high: unsafe impulse | `UNAPPROVED` |
| 3 | `descent_velocity_m_s` | `m/s` | `null` | Needs extra evidence / owner value | `ep01` `-0.0989 m/s → 496.85 N`, `-0.0229 m/s → 38.34 N` | Directly governs impact energy | `UNAPPROVED` |
| 4 | `max_descent_velocity_m_s` | `m/s` | `null` | Needs extra evidence / owner value | Upper clamp on commanded descent velocity | Prevents velocity runaway | `UNAPPROVED` |
| 5 | `descent_acceleration_limit_m_s2` | `m/s^2` | `null` | Needs extra evidence / owner value | Caps velocity ramp rate | Smooths contact onset | `UNAPPROVED` |
| 6 | `descent_step_limit_m` | `m` | `null` | Explicit safety approval | Caps per-tick displacement regardless of `dt` | Prevents large step jump | `UNAPPROVED` |
| 7 | `max_descent_duration_s` | `s` | `null` | Explicit safety approval | Time-based descent timeout | Prevents indefinite descent | `UNAPPROVED` |
| 8 | `max_descent_steps` | `steps` | `null` | Explicit safety approval | Step-based secondary cap | Bounds total run length | `UNAPPROVED` |
| 9 | `contact_hold_duration_s` | `s` | `null` | Explicit safety approval | Time-based dwell after contact detection | Bounds contact loading duration | `UNAPPROVED` |
| 10 | `retract_velocity_m_s` | `m/s` | `null` | Explicit safety approval | Upward retraction speed after contact/abort | Prevents violent snap-back | `UNAPPROVED` |
| 11 | `retract_clearance_m` | `m` | `null` | Evidence sufficient for owner decision | Clear above `z = 0.035 m` rim | Safe post-touch separation | `UNAPPROVED` |
| 12 | `max_below_rim_m` | `m` | `null` | Evidence sufficient for owner decision | Verified rim geometry (`z = 0.035 m`) | Bounds maximum penetration | `UNAPPROVED` |
| 13 | `descent_requires_fine_alignment` | `bool` | `null` | Evidence sufficient for owner decision | Alignment radial error verified (`min 0.865 mm`) | Prevents off-center rim strike | `UNAPPROVED` |
| 14 | `max_dt_jump_ratio` | `ratio` | `null` | Evidence sufficient for owner decision | Authoritative `dt = 0.010 s` (100 Hz) | Rejects simulator timestep spikes | `UNAPPROVED` |

## Separate Operational Decisions (Non-Numerical)
1. Approve **lifecycle-only** live test (`AC33R-D4`) with `shutdown_on_owner_thread=True` before contact qualification.
2. Select `call_sim_ctx_stop=False` (Strategy B) vs `call_sim_ctx_stop=True` for lifecycle verification.
3. Confirm AC.32S (`probe1_contact_touch_diagnostic_ac32s_v1.0`) over legacy AC.32.
