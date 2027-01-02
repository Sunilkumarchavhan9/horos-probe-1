# HOROS PROBE-1 — AC.32S Timestep-Invariant Controller Design Spec

**Date:** 2027-01-01  
**Module:** `Research-003/src/probe1_3d/franka_contact_touch_diagnostic_ac32s.py`  
**Version:** `probe1_contact_touch_diagnostic_ac32s_v1.0`  
**SHA-256:** `6171e49f0624e147e5a0ea1ab6f287a73861ec0d45554563a0b82867274029dc`  
**Status:** **`READY_FOR_AC33_ENGINEERING_REVIEW`**

## 1. Velocity-Driven Control Law
During `CONTROLLED_DESCENT`:
- `target_v = min(descent_velocity_m_s, max_descent_velocity_m_s)`
- `v_next = min(target_v, current_descent_vel_m_s + descent_acceleration_limit_m_s2 * control_dt_s)`
- `step_dz = min(v_next * control_dt_s, descent_step_limit_m, max(0.0, tip_z - z_min_allowed))`
- `dx_ee = (0.0, 0.0, -step_dz)`
- Elapsed time integrates physically: `descent_elapsed_s += control_dt_s`; `contact_hold_elapsed_s += control_dt_s`.

## 2. Preserved Stage Machine
`APPROACH → ALIGNMENT → CONTROLLED_DESCENT → CONTACT_DETECTION → CONTACT_HOLD → SAFE_RETRACTION → COMPLETE`  
*(plus fail-closed `ABORT` on any safety, force, sensor, timestamp, or timestep violation)*

## 3. Approval Status
All 14 motion/force/timing safety parameters in `phase23ac32s_contact_touch_candidate_01.json` are `null` / `REQUIRES_ENGINEERING_APPROVAL`. Only verified geometry (`peg_radius_m = 0.010`, `hole_radius_m = 0.01045`) and verified timing constants (`500 Hz` physics / `100 Hz` control) carry non-approval provenance.
