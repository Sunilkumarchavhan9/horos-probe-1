# HOROS PROBE-1 — AC.33R1 D3 Orientation Guard Report

**Date:** 2027-01-02  
**Defect:** `AC33R-D3` — **REMEDIATED**

## Fix Summary
- Added `validate_peg_quat_wxyz_downward(peg_quat_wxyz)` and invoked it directly inside `FrankaContactTouchDiagnosticAC32S.step()` on every step before computing motion commands.
- Enforces: non-`None`, valid 4-element numeric sequence `(w, x, y, z)`, finite values, unit quaternion norm (`|norm - 1.0| <= 1e-3`), and downward-pointing world Z-axis (`axis_z_world = 1 - 2*(x² + y²) < 0.0`, consistent with `isaac_live_scene.py` / AC.31 `peg_pointing_down_in_world`).
- Direct controller calls bypassing the harness cannot descend with missing, malformed, unnormalized, or upward-pointing orientations.
- Harness-level orientation guard in `phase23ac33_offline_harness.py` is preserved as independent defense-in-depth.
- **Verified by:** `test_d3_orientation_guard_enforced_inside_controller_without_harness`, `test_d3_orientation_becoming_invalid_during_descent_aborts_immediately`.
