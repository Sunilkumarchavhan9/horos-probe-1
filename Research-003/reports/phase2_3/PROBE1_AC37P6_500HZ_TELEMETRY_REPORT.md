# HOROS PROBE-1 — AC.37P6 500 Hz Telemetry Report

**Date:** 2027-01-02

- Target: `physics_dt = 0.002 s`, `500 Hz`, `update_period = 0.0`.
- Prior live proof (AC.37P4): `all_dts_exact_500hz = true`, `timestamps_strictly_monotonic = true` across `430` substeps.
- Offline validator (`validate_500hz_substep_stream()`) rejects missing, repeated, out-of-order, and downsampled frames.
