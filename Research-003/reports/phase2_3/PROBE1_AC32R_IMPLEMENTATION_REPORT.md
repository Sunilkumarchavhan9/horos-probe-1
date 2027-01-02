# HOROS PROBE-1 — AC.32R Implementation & Verification Report

**Date:** 2027-01-01  
**Final Status:** **`READY_FOR_OWNER_DECISIONS`** *(NOT `READY_TO_EXECUTE`)*  
**Repository / Branch:** `Sunilkumarchavhan9/horos-probe-1` / `research/probe1-p23-live-isaac-qualification`  
**Initial & Final HEAD (unchanged):** `03f726194a9dbdbc606efef643f758d95ce4ac9c`  
**Live Execution / Spending:** Zero Modal jobs, zero GPU allocations, zero Isaac Sim runs, `$0.00` spent, zero commits/pushes.

## 1. Preserved Evidence & SHA-256 Manifest
| Artifact | SHA-256 / Size | Status |
|---|---|---|
| `Research-003/src/probe1_3d/franka_contact_touch_diagnostic_ac32.py` | `eb701d6967893e13de73d986fd62a6c3f7b92427f754c4026e34e2593745221e` | Unchanged |
| `Research-003/configs/phase23ac32_contact_touch_01.json` (canonical) | `b3b7afdea2b276c2bf09bc57671360d08b5fdfbec997258da6b2fe673ab894c3` | Unchanged |
| `Research-003/configs/phase23ac32r_contact_touch_candidate_01.json` (new review candidate) | `af00f7230699c1733de26ec3c5977f22c32d3b5d5d1b3c529b055cfae13734d7` | New (non-executable) |
| `ac31_contact_diagnostic_payload.json` (scratch evidence) | `1,462,969 B` | Unchanged |
| `PROBE1_AC31_CONTACT_DIAGNOSTIC_EXECUTION_REPORT.md` | Verified preserved | Unchanged |
| `phase23p_single_episode_collector.py` / `phase21_episode_collector.py` | Verified preserved | Unchanged |

## 2. New Files Created in AC.32R
1. `Research-003/configs/phase23ac32r_contact_touch_candidate_01.json`
2. `Research-003/tests/test_phase23ac32r_engineering_review.py`
3. `Research-003/reports/phase2_3/PROBE1_AC32R_ENGINEERING_PARAMETER_REVIEW.md`
4. `Research-003/reports/phase2_3/PROBE1_AC32R_HISTORICAL_FORCE_SPIKE_FORENSIC_REPORT.md`
5. `Research-003/reports/phase2_3/PROBE1_AC32R_RUNNER_INTEGRATION_PLAN.md`
6. `Research-003/reports/phase2_3/PROBE1_AC32R_SAFETY_REVIEW.md`
7. `Research-003/reports/phase2_3/PROBE1_AC32R_IMPLEMENTATION_REPORT.md`
8. `Research-003/reports/phase2_3/PROBE1_AC32R_OWNER_DECISION_CHECKLIST.md`

## 3. Offline Test Results
- **Focused AC.32 + AC.32R suites:**
  - Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests/test_phase23ac32_contact_touch.py tests/test_phase23ac32r_engineering_review.py -v`
  - Result: **`16 passed in 1.56s`** (`0` failed, `0` skipped)
- **Full `Research-003` regression suite:**
  - Command: `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests -q --tb=short`
  - Result: **`652 passed, 8 skipped in 49.49s`** (`0` failed; `+8` vs prior `644 passed, 8 skipped` baseline).

## 4. Major Technical Finding Surfaced by AC.32R
Raw `ep01` frames `209–212`, `237–240`, and `384–387` establish a clear correlation between pre-impact downward velocity (`vz`) and peak `+Z` rim-impact force (`-0.0989 m/s → 496.85 N`, `-0.0395 m/s → 40.99 N`, `-0.0229 m/s → 38.33 N`). AC.32's proposed `descent_step_m = 0.0010 m` at `100 Hz` commands **`0.10 m/s`**, matching the exact impact speed behind the `496.85 N` spike. It is explicitly flagged `HIGH_RISK_AT_100HZ` for owner review.
