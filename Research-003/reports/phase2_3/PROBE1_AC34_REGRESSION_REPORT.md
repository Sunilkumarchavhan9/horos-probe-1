# HOROS PROBE-1 — AC.34 Regression Report

**Date:** 2027-01-02  
**Focused AC.32 + AC.32R + AC.32S + AC.33 + AC.33R1 + AC.33R2 Suites:**
- Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests/test_phase23ac32_contact_touch.py tests/test_phase23ac32r_engineering_review.py tests/test_phase23ac32s_timestep_invariant.py tests/test_phase23ac33_end_to_end_harness.py tests/test_phase23ac33r1_remediation.py tests/test_phase23ac33r2_lifecycle_shutdown.py -v`
- Result: **`56 passed in 2.34s`** (`0` failed, `0` skipped)

**Full `Research-003` Regression Suite:**
- Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests -q --tb=short`
- Result: **`692 passed, 8 skipped in 51.04s`** (`0` failed)
