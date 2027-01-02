# HOROS PROBE-1 — AC.33R Independent Safety Audit

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_DECISIONS`**

## Verified Safety Controls
- Excessive contact force (`control-step` + `500 Hz` substep peak when provided) → fail-closed `ABORT`.
- Missing/non-finite/wrong-shape `contact_force_n` or `contact_sensor_valid=False` → fail-closed `ABORT` (never treats missing as `0.0 N`).
- Missing/invalid/mismatched/jumping `control_dt_s` or non-monotonic `timestamp_ns` → fail-closed `ABORT`.
- Max descent envelope (`hole_z - max_below_rim_m`) + `max_descent_duration_s` + `max_descent_steps` → `SAFE_RETRACTION` (unbounded descent impossible).
- Artifact pipeline requires explicit `allow_diagnostic_artifact_return=True` on **both** encode and receive sides (verified directly during AC.33 testing).

## Verified Defects / Gaps Requiring Pre-Live Hardening
1. **`AC33R-D1` (MEDIUM):** `FrankaContactTouchDiagnosticAC32S.__init__()` has hard-coded numerical defaults for all 14 unapproved parameters (safe only when instantiated through `validate_ac33_review_config()`).
2. **`AC33R-D2` (MEDIUM):** `expected_substeps_per_control` and `substep_force_norms_n` are both `Optional` (`None` default) in `FrankaContactTouchDiagnosticAC32S`. Omitting them silently skips `500 Hz` peak-force checking and falls back to the `100 Hz` control sample.
3. **`AC33R-D3` (LOW-MEDIUM):** Peg-orientation gating (`invalid_peg_orientation`) exists at the runner/harness layer (`phase23ac33_offline_harness.py`), not inside `FrankaContactTouchDiagnosticAC32S.step()`.
4. **`AC33R-D4` (KNOWN EXTERNAL):** Isaac Sim 5.1.0 `SHUTDOWN_INCOMPLETE` (`15.007 s` teardown timeout) remains unresolved operationally; telemetry integrity is unaffected.
