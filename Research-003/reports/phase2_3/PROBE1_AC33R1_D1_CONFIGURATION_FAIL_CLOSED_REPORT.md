# HOROS PROBE-1 — AC.33R1 D1 Configuration Fail-Closed Report

**Date:** 2027-01-02  
**Defect:** `AC33R-D1` — **REMEDIATED**  
**File Modified:** `Research-003/src/probe1_3d/franka_contact_touch_diagnostic_ac32s.py` (`118baa048377605a014ee4261d6786a2691af7f579db9a67a6affb411aa64029`)

## Fix Summary
- Removed ALL hard-coded numerical defaults for the 14 owner-controlled engineering parameters from `FrankaContactTouchDiagnosticAC32S.__init__()`.
- All 14 parameters are now **required keyword-only arguments** validated with strict helpers (`_require_positive_float`, `_require_nonneg_float`, `_require_positive_int`, `_require_bool`) rejecting `None`, `bool`, missing, non-numeric, non-finite, and invalid relational values (`abort <= contact`, `max_v < v`, `max_dt_jump_ratio <= 1.0`).
- Offline tests use an explicitly named `_test_only_ctrl()` fixture factory; zero defaults remain in production code.
- **Verified by:** `test_d1_direct_constructor_rejects_missing_or_null_parameters`, `test_d1_rejects_nonfinite_and_invalid_parameter_values`.
