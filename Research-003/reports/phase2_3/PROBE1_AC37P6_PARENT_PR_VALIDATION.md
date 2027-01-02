# HOROS PROBE-1 — AC.37P6 Parent Prim Validation

**Date:** 2027-01-02

- **Exact hierarchy verified offline (`test_phase23ac37p6_parent_prim_fix.py`, SHA-256 `320C5C7AF403309FC2F9C1864096A21C38C01693268338C388454E95F486FCF5`):**
  1. `/World`
  2. `/World/envs`
  3. `/World/envs/env_0`
  4. `/World/envs/env_0/HoleFixture`
- **All 4 wall filter paths match parent & order:** `wall_pos_x`, `wall_neg_x`, `wall_pos_y`, `wall_neg_y`.
- **Missing stage fails closed** with `RuntimeError("USD stage is not initialized...")`.
