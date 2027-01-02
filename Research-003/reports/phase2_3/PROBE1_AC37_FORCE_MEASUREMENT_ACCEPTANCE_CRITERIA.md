# HOROS PROBE-1 — AC.37 Force Measurement Acceptance Criteria

**Date:** 2027-01-02

- **Infrastructure success** (container boots, exits `0`, artifact verified) is **distinct** from **scientific success**.
- **Valid contact detection:** Sustained nonzero `500 Hz` force response above owner-approved `contact_force_threshold_n` **correlated in time** with peg-rim proximity/contact state (not isolated spike/noise alone).
- **Valid force measurement:** Complete `5 / 5` `500 Hz` substep records per control step across all `4` wall filters, finite values, consistent world frame & Newtons (`N`).
- **Invalid force telemetry:** Missing, NaN/Inf, truncated substep count, wrong units/frame, or unaligned timestamps → fail-closed abort.
- **Excessive force / penetration:** Any substep peak ≥ owner-approved `abort_force_threshold_n` or depth > `max_below_rim_m` → immediate abort & retract.
- **Successful retraction:** Peg rises cleanly to owner-approved `retract_clearance_m` with force returning to baseline.
