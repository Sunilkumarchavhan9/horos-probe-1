# HOROS PROBE-1 — AC.33R1 D2 Force Telemetry Enforcement Report

**Date:** 2027-01-02  
**Defect:** `AC33R-D2` — **REMEDIATED**

## Fix Summary
- `expected_substeps_per_control` is now a **required** positive integer at construction (no `None` default).
- `substep_force_norms_n` is now a **required** argument on every `FrankaContactTouchDiagnosticAC32S.step()` call.
- Missing (`None`), non-iterable, wrong-length (`!= expected_substeps_per_control`), negative, `bool`, or non-finite substep samples trigger immediate fail-closed `ABORT` (`missing_substep_telemetry` / `invalid_substep_force_value`).
- **Zero fallback to 100 Hz control-rate force samples** is permitted. Inter-step spikes exceeding `abort_force_threshold_n` abort immediately even when the 100 Hz sample reads `0.0 N`.
- **Verified by:** `test_d2_missing_or_malformed_substep_force_telemetry_aborts_fail_closed`, `test_d2_interstep_substep_peak_triggers_abort_even_when_control_force_is_zero`.
