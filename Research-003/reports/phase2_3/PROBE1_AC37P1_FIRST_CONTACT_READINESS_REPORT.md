# HOROS PROBE-1 — AC.37P1 First-Contact Readiness Report

**Date:** 2027-01-02  
**Final Status:** **`BLOCKED_BY_MISSING_PHYSICAL_EVIDENCE`** *(NOT `READY_TO_EXECUTE`)*  
**Controls:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`  
**Live Activity / Spend:** Zero Modal launches, zero GPU allocations, zero Isaac Sim runs, `$0.00` spent, zero commits/pushes.

## Verified Baseline (Unchanged)
- Branch / HEAD: `research/probe1-p23-live-isaac-qualification` / `03f726194a9dbdbc606efef643f758d95ce4ac9c`
- `franka_contact_touch_diagnostic_ac32s.py`: `118BAA048377605A014EE4261D6786A2691AF7F579DB9A67A6AFFB411AA64029`
- `phase23ac37_pre_shutdown_capture.py`: `69A6FB6D8D5E382E7555893B0392EC64744CC97D9F3794C5FDEF0D7F172B57BF`
- `phase23ac37_first_contact_review_01.json`: `8022CA3A764E71EA09555FAAD4C1AFA562145CD22742F16EB4B2AF2907201956`
- Offline test baseline: `696 passed, 8 skipped in 50.95s` (no code modified in AC.37P1; no redundant rerun needed).

## Why Status Is `BLOCKED_BY_MISSING_PHYSICAL_EVIDENCE`
1. **No live under-load force evidence:** `AC.31` recorded `0 / 1,300` nonzero force samples; hardware load-cell limits are absent from the repository.
2. **Alignment convergence unverified live:** AC.31 best radial error (`0.865 mm`) is `2.96×` above `fine_alignment_threshold_m` (`0.2925 mm`); `descent_requires_fine_alignment = true` retained as recommended safety policy.
3. **`0 / 14` owner-approved parameters:** All remain `null` and fail-closed.

## First-Contact Acceptance Criteria (Separated)
- **Infrastructure success:** Pre-close artifact SHA-256 valid, `returncode = 0`, `0` active Modal containers, `5/5` substep records per control step.
- **Scientific success:** Sustained `500 Hz` force correlated in time with peg-rim proximity/contact, valid orientation, bounded depth & force, clean retraction to approved clearance.
