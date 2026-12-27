# HOROS PROBE-1 — Phase 2.0 Dataset Integrity Report

**Dataset Qualification Status:** **Validator implemented & unit-tested; no live Phase 2.0 episode collected yet.**

- `validate_first_episode_payload()` enforces:
  - Exact `episode_id == "p16_nominal_approach_00"`.
  - Exact `400` control steps and `80` HDF5 observation frames (`1:5` alignment).
  - Strictly increasing non-bool integer `timestamp_ns`.
  - Finite `(7,)` `q_rad`, `dq_rad_s`, `q_target_rad` within Franka joint limits.
  - Zero fabricated values in signals marked `UNAVAILABLE`.
  - Zero `collision_violation` or `torque_limit_violation` flags.
- Verified with pure CPU synthetic software-fixture tests (`test_phase20_first_episode.py`).
