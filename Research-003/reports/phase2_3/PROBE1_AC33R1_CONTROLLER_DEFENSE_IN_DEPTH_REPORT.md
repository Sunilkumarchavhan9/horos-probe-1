# HOROS PROBE-1 — AC.33R1 Controller Defense-in-Depth Report

**Date:** 2027-01-02  
**Status:** **`READY_FOR_AC34_PREFLIGHT_REVIEW`**

`FrankaContactTouchDiagnosticAC32S` now independently enforces all safety conditions even when invoked directly without `phase23ac33_offline_harness.py`:
- Explicit validated configuration (all 14 parameters required, zero defaults) — **D1 closed**
- Mandatory full-rate physics substep force array & peak checking — **D2 closed**
- Mandatory downward unit-quaternion peg orientation validation — **D3 closed**
- Timestep validity, monotonicity, expected-dt match, and abrupt-jump abort
- Joint-state finiteness, peg-tip finiteness, radial divergence guard
- Bounded descent envelope, physical duration timeout, step cap, contact hold, safe retraction

`phase23ac33_offline_harness.py` retains all independent runner-level defense-in-depth checks (orientation, FK error, RPC dual SHA-256 verification, honest `SHUTDOWN_INCOMPLETE` classification).
