# HOROS PROBE-1 — Unified Contract Validation Report

**Date:** 2027-01-02  
**Focused Suites (`test_phase1_unified_embodied_contract.py` + `AC.37P5` + `AC.37P3`):** **`20 passed in 1.91s`** (`0` failed, `0` skipped)  
**Full `Research-003` Regression Suite:** **`726 passed, 8 skipped in 51.23s`** (`0` failed; `+8` new Phase 1 contract tests over prior `718 passed, 8 skipped` baseline)

## Verified Invariants
1. Round-trip JSON serialization preserves `contract_version`, `coordinate_frame`, `units`, `None`, `False` masks, and canonical `observable_sha256`.
2. `contact_resultant_force_w = contact_normal_force_w + contact_friction_force_w` with zero `net_forces_w` double-counting.
3. Missing normal or missing friction stays `None` (in records) and `NaN` (in batches) with `mask = False` — never fabricated zeros.
4. `wrench_6d` mask is unconditionally `False`; non-`None` `wrench_6d` is rejected.
5. Privileged fields are rejected by `assert_no_privileged_keys_in_observable()` and excluded from observable JSON exports.
6. Existing `LOCKED_FRANKA_TASK_CONTRACT` (`14/7`) remains untouched and compatible.
7. Tampered `observable_sha256` fails closed on deserialization.
