# HOROS PROBE-1 — AC.32S Owner Decision Checklist

**Date:** 2027-01-01  
**Gate Status:** **`READY_FOR_AC33_ENGINEERING_REVIEW`** *(NOT `READY_TO_EXECUTE`)*  
**Boundaries:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`

Decisions required from the owner before AC.33 integration or live execution:
- [ ] Confirm selection of **AC.32S** (`probe1_contact_touch_diagnostic_ac32s_v1.0`) over legacy step-based AC.32.
- [ ] Approve explicit physical values for all 14 `null` parameters in `phase23ac32s_contact_touch_candidate_01.json` (`contact_force_threshold_n`, `abort_force_threshold_n`, `descent_velocity_m_s`, `max_descent_velocity_m_s`, `descent_acceleration_limit_m_s2`, `descent_step_limit_m`, `max_descent_duration_s`, `max_descent_steps`, `contact_hold_duration_s`, `retract_velocity_m_s`, `retract_clearance_m`, `max_below_rim_m`, `descent_requires_fine_alignment`, `max_dt_jump_ratio`).
- [ ] Authorize AC.33 runner wiring (`phase21_episode_collector.py` / `phase23p_single_episode_collector.py`) behind `diagnostic_mode=True` with zero fallback.
- [ ] Issue separate, fresh single-run authorization bound to the final frozen AC.32S config SHA-256 (`retries=0`, `1 x L40S`, `$1.00` client-side guard).
