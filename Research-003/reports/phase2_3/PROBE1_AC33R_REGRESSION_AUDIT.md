# HOROS PROBE-1 — AC.33R Regression Audit

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_DECISIONS`**

Independent re-execution confirmed against `HEAD = 03f726194a9dbdbc606efef643f758d95ce4ac9c`:

- **Focused AC.32 + AC.32R + AC.32S + AC.33 suites:**
  - Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests/test_phase23ac32_contact_touch.py tests/test_phase23ac32r_engineering_review.py tests/test_phase23ac32s_timestep_invariant.py tests/test_phase23ac33_end_to_end_harness.py -v`
  - Result: **`36 passed in 2.51s`** (`0` failed, `0` skipped)
- **Full `Research-003` regression suite:**
  - Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests -q --tb=short`
  - Result: **`672 passed, 8 skipped in 50.63s`** (`0` failed; matches reported baseline exactly).
