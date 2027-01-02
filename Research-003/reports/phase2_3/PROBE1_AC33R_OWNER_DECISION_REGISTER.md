# HOROS PROBE-1 — AC.33R Consolidated Owner Decision Register

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_DECISIONS`** *(zero decisions approved on owner's behalf)*

1. **Evidence sufficient for owner decision:** `max_below_rim_m`, `retract_clearance_m`, `descent_requires_fine_alignment`, `max_dt_jump_ratio`.
2. **Additional engineering evidence / hardening required:** `contact_force_threshold_n`, `abort_force_threshold_n`, `descent_velocity_m_s`, `max_descent_velocity_m_s`, `descent_acceleration_limit_m_s2`, plus pre-live hardening for `AC33R-D1` (remove constructor defaults), `AC33R-D2` (require 5-sample `500 Hz` substep input), and `AC33R-D3` (in-controller orientation gate).
3. **Explicit safety approval required:** `descent_step_limit_m`, `max_descent_duration_s`, `max_descent_steps`, `contact_hold_duration_s`, `retract_velocity_m_s`.
4. **Live execution authorization required:** fresh single-run authorization bound to final frozen config SHA-256 (`1 x L40S`, `retries=0`, `$1.00` client-side spend guard, `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`).
