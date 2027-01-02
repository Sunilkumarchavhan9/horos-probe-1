# HOROS PROBE-1 — AC.33R Final Independent Audit Report

**Date:** 2027-01-01  
**Final Status:** **`READY_FOR_OWNER_DECISIONS`** *(NOT `READY_TO_EXECUTE`)*  
**Repository / Branch / HEAD (unchanged):** `Sunilkumarchavhan9/horos-probe-1` / `research/probe1-p23-live-isaac-qualification` / `03f726194a9dbdbc606efef643f758d95ce4ac9c`  
**Working Tree:** `42` status entries (all preserved; zero resets/commits/pushes).  
**Live Execution / Spending:** Zero Modal jobs, zero GPU allocations, zero Isaac Sim runs, `$0.00` spent.

## Independent Findings Summary
- **All prior SHA-256 hashes verified unchanged:** AC.32, AC.32R, AC.32S, AC.33 source & config hashes match prior records bit-for-bit.
- **All raw telemetry metrics independently reproduced:** AC.31 (`fa250093...`, `260` frames, `1,300` substeps) and `ep01` (`400` frames, `79` nonzero, `69 >= 0.5 N`, `496.850404 N` peak, `7.62284 N·s` integral).
- **Verified Defects Found (must be closed before live AC.34 execution):**
  1. `AC33R-D1`: `FrankaContactTouchDiagnosticAC32S.__init__()` exposes hard-coded defaults even though configs are `null`.
  2. `AC33R-D2`: `expected_substeps_per_control` and `substep_force_norms_n` default to `None` inside AC.32S (risking silent fallback to `100 Hz` force check if caller omits them).
  3. `AC33R-D3`: Peg-orientation gate lives only in the harness wrapper, not inside `FrankaContactTouchDiagnosticAC32S.step()`.
  4. `AC33R-D4`: Known Isaac Sim 5.1.0 `SHUTDOWN_INCOMPLETE` (`15.007 s` teardown timeout).
- **Authorization Status:** `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0`.
- **Regression Verification (independently confirmed):**
  - Focused AC.32–AC.33 suites: **`36 passed in 2.51s`** (`0` failed, `0` skipped)
  - Full `Research-003` regression suite: **`672 passed, 8 skipped in 50.63s`** (`0` failed)
