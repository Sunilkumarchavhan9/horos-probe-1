# HOROS PROBE-1 — AC.32S Safety Review

**Date:** 2027-01-01  
**Status:** **`READY_FOR_AC33_ENGINEERING_REVIEW`**

AC.32S inherits every AC.32 / AC.32R fail-closed safety guard and adds four timestep-specific protections:
1. **Missing / invalid `control_dt_s` abort:** rejects `None`, `bool`, `<= 0`, `NaN`, and `Inf`.
2. **Interface mismatch abort:** optional `expected_control_dt_s` check prevents silent frequency changes.
3. **Abrupt timestep jump abort:** rejects `dt_s > prev_dt_s * max_dt_jump_ratio`, preventing sudden displacement spikes on stalled frames.
4. **Physical duration bounds:** both `max_descent_duration_s` and `contact_hold_duration_s` integrate real elapsed seconds rather than raw step counts, preventing faster/slower behavior at different update frequencies.

Remaining risks prior to AC.33 live execution: unapproved physical parameter values, unmeasured sensor noise floor under load, `15.007 s` Isaac Sim `SHUTDOWN_INCOMPLETE` timeout, and `v1.0` vs `v1.1` impact-force verification.
