# HOROS PROBE-1 — AC.32S Controller Integration Review

**Date:** 2027-01-01  
**Status:** **`READY_FOR_AC33_ENGINEERING_REVIEW`** *(isolated; live runner untouched)*

- `ALLOWED_CONTROLLER_VERSIONS` in `phase21_episode_collector.py` retains **only** V1, V2, and V2.1 (verified by automated test).
- Both AC.32 (`franka_contact_touch_diagnostic_ac32.py`) and AC.32S (`franka_contact_touch_diagnostic_ac32s.py`) remain isolated and non-executable via the live runner.
- Proposed AC.33 integration requirements:
  1. Register `probe1_contact_touch_diagnostic_ac32s_v1.0` strictly behind `diagnostic_mode=True` with zero fallback.
  2. Pass authoritative `control_dt_s` from the simulator backend (never hard-code `0.01`).
  3. Pass all `5` `500 Hz` `substep_force_norms_n` into `step()`.
  4. Verify SHA-256 of controller source and owner-approved frozen config before launch.
  5. Keep `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0`, and `retries=0`.
