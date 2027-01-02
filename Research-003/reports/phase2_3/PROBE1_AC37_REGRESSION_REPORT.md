# HOROS PROBE-1 — AC.37 Regression Report

**Date:** 2027-01-02  
**Focused AC.37 + AC.32–AC.33R2 suites:**
- Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests/test_phase23ac37_pre_shutdown_capture.py tests/test_phase23ac33r2_lifecycle_shutdown.py tests/test_phase23ac33r1_remediation.py tests/test_phase23ac33_end_to_end_harness.py tests/test_phase23ac32s_timestep_invariant.py tests/test_phase23ac32r_engineering_review.py tests/test_phase23ac32_contact_touch.py -v`
- Result: **`60 passed in 2.33s`** (`0` failed, `0` skipped)

**Full `Research-003` regression suite:**
- Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests -q --tb=short`
- Result: **`696 passed, 8 skipped in 50.95s`** (`0` failed; `+4` new AC.37 tests over prior `692 passed, 8 skipped` baseline)
