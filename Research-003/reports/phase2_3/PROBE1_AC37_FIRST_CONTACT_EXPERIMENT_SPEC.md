# HOROS PROBE-1 — AC.37 First-Contact Experiment Spec

**Date:** 2027-01-02  
**Status:** Design only — **NON-EXECUTABLE** (`executable: false`, `14 / 14` parameters `null`)

## Architecture Stack
- Controller: `probe1_contact_touch_diagnostic_ac32s_v1.0` (`D1`–`D3` enforced)
- Lifecycle: `phase21_episode_collector.py` (`shutdown_on_owner_thread=True`, `call_sim_ctx_stop=False`, `15.0 s` timeout)
- Artifact capture: `phase23ac37_pre_shutdown_capture.py` (serialize/flush/hash **before** `sim_app.close()`)
- Runtime: Isaac Sim `5.1.0`, `im-wL9XuJayzChwRHFFcTmd43`, `1 × NVIDIA L40S`, `500 Hz` physics / `100 Hz` control / `20 Hz` obs

## Measurements Required
Actual physical contact detection, full `500 Hz` per-substep `force_matrix_w` (4 wall filters), peak contact force, per-axis force, contact duration, force-time integral, peg-tip position, peg orientation, contact-state timing, controller response, and retraction outcome.

## Explicit Separation
Target altitude alone **never** counts as proof of physical contact. Abort conditions include missing/invalid `500 Hz` telemetry (`D2`), invalid orientation (`D3`), force ≥ approved `abort_force_threshold_n`, penetration > `max_below_rim_m`, timestep jump > `max_dt_jump_ratio`, timeout, or incomplete shutdown.
