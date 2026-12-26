# HOROS PROBE-1 — Phase 1.4.1 Fitting/Evaluation Equivalence Report

**Verdict:** **`EFFECTIVE_PLANT_IMPLEMENTATION_EQUIVALENT`** *(exact to `1e-12` for static `J1/J3`, bounded `< 1e-4 rad` / `< 1e-3 rad/s` when `J1/J3` move within a control step)*  
**Regression Test:** `Research-003/tests/test_fitting_eval_equivalence.py` (**`2 passed in 0.38s`**, `EXIT=0`)

| Test Case | Tolerance | Result |
| --- | --- | :---: |
| `test_cofactor_3x3_matches_full_7x7_for_static_j1_j3` (5 random trials: `±` coupling, friction, saturation, limits) | `atol=1e-12, rtol=1e-12` | **`PASSED`** |
| `test_cofactor_3x3_bounded_difference_when_j1_j3_move` (80 steps, active `J1/J3` motion) | `max_q < 1e-4 rad`, `max_dq < 1e-3 rad/s` | **`PASSED`** |

The small bounded difference when `J1/J3` move arises solely because the optimizer freezes `cfg_mod = 1 + 0.05 * cos(q1 - q3)` per 100 Hz control step rather than per 500 Hz substep. No silent replacement or retuning was performed.
