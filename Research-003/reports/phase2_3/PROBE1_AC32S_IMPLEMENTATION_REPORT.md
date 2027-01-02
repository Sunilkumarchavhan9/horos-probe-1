# HOROS PROBE-1 — AC.32S Implementation Report

**Date:** 2027-01-01  
**Final Status:** **`READY_FOR_AC33_ENGINEERING_REVIEW`** *(NOT `READY_TO_EXECUTE`)*  
**Repository / Branch:** `Sunilkumarchavhan9/horos-probe-1` / `research/probe1-p23-live-isaac-qualification`  
**Initial & Final HEAD (unchanged):** `03f726194a9dbdbc606efef643f758d95ce4ac9c`  
**Live Execution / Spending:** Zero Modal jobs, zero GPU allocations, zero Isaac Sim runs, `$0.00` spent, zero commits/pushes.

## 1. Preserved Artifacts & SHA-256 Manifest
| Artifact | SHA-256 | Status |
|---|---|---|
| `Research-003/src/probe1_3d/franka_contact_touch_diagnostic_ac32.py` | `eb701d6967893e13de73d986fd62a6c3f7b92427f754c4026e34e2593745221e` | Unchanged |
| `Research-003/configs/phase23ac32_contact_touch_01.json` | `b3b7afdea2b276c2bf09bc57671360d08b5fdfbec997258da6b2fe673ab894c3` | Unchanged |
| `Research-003/configs/phase23ac32r_contact_touch_candidate_01.json` | `af00f7230699c1733de26ec3c5977f22c32d3b5d5d1b3c529b055cfae13734d7` | Unchanged |
| `Research-003/src/probe1_3d/franka_contact_touch_diagnostic_ac32s.py` (new) | `6171e49f0624e147e5a0ea1ab6f287a73861ec0d45554563a0b82867274029dc` | New (isolated) |
| `Research-003/configs/phase23ac32s_contact_touch_candidate_01.json` (new) | `17b1d7caaa2791d1da36692479a9c32a1b93f93e40e28f3cf711d41a894672e5` | New (non-executable) |

## 2. Offline Validation Results
- **Focused AC.32 + AC.32R + AC.32S suites:**
  - Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests/test_phase23ac32_contact_touch.py tests/test_phase23ac32r_engineering_review.py tests/test_phase23ac32s_timestep_invariant.py -v`
  - Result: **`26 passed in 1.71s`** (`0` failed, `0` skipped)
  - Verified timestep invariance across **`50 Hz`, `100 Hz`, `200 Hz`, and `500 Hz`**, monotonic convergence to exact analytical integral (`-0.0015 m` over `0.20 s`), smooth variable timesteps, abrupt `dt_s` jump aborts, and duration-based timeout/hold semantics.
- **Full `Research-003` regression suite:**
  - Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests -q --tb=short`
  - Result: **`662 passed, 8 skipped in 48.03s`** (`0` failed; `+10` vs prior `652 passed, 8 skipped` baseline).
