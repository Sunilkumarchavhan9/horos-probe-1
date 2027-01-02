# HOROS PROBE-1 — AC.33 Safety Case

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_REVIEW`**

Covers excessive contact force, high-velocity approach, contact penetration, delayed contact detection, sensor disagreement, invalid force telemetry, coordinate frame errors, unexpected alignment contact, controller instability, failure to stop/retract, artifact corruption, RPC timeout, and `SHUTDOWN_INCOMPLETE`.

- Every failure mode has a deterministic fail-closed handler verified in `test_phase23ac32_contact_touch.py`, `test_phase23ac32r_engineering_review.py`, `test_phase23ac32s_timestep_invariant.py`, and `test_phase23ac33_end_to_end_harness.py`.
- **Critical residual risk:** all 14 AC.32S safety parameters remain unapproved (`null`), contact sensor response **under live load** has not yet been measured on Isaac Sim 5.1.0, and the known `15.007 s` Isaac Sim teardown timeout (`SHUTDOWN_INCOMPLETE`) persists.
- **Offline integration does NOT prove physical safety.** Live execution requires explicit owner parameter closure and a fresh single-run authorization bound to the frozen config SHA-256.
