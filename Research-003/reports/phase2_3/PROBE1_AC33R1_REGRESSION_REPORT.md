# HOROS PROBE-1 — AC.33R1 Regression Report

**Date:** 2027-01-02  
**Status:** **`READY_FOR_AC34_PREFLIGHT_REVIEW`**

- **Focused AC.32 + AC.32R + AC.32S + AC.33 + AC.33R1 suites:**
  - Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests/test_phase23ac32_contact_touch.py tests/test_phase23ac32r_engineering_review.py tests/test_phase23ac32s_timestep_invariant.py tests/test_phase23ac33_end_to_end_harness.py tests/test_phase23ac33r1_remediation.py -v`
  - Result: **`42 passed in 6.17s`** (`0` failed, `0` skipped)
- **Full `Research-003` regression suite:**
  - Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests -q --tb=short`
  - Result: **`678 passed, 8 skipped in 53.94s`** (`0` failed; `+6` new remediation tests over AC.33R baseline `672 passed, 8 skipped`)
