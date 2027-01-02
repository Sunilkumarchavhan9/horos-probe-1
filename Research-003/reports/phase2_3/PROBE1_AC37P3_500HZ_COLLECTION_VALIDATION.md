# HOROS PROBE-1 — AC.37P3 500 Hz Collection Validation

**Date:** 2027-01-02

- Physics timing: `physics_dt = 0.002 s` (`500 Hz`), `update_period = 0.0` (every physics step).
- `validate_500hz_substep_stream()` in `contact_sensor_ac37p3.py` verifies:
  - Exact sample count (`expected_control_steps × 5`).
  - Strictly monotonic integer `timestamp_ns` (`Δt = 2,000,000 ± 100,000 ns`).
  - Rejects missing frames, repeated timestamps, out-of-order samples, silent `100 Hz` downsampling, and missing `normal_available` or `friction_available` flags.
