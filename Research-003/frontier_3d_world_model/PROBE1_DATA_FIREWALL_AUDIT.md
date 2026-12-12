# HOROS PROBE-1 — Data Firewall & Split Isolation Audit

**Implementation:** `Research-003/src/probe1_3d/dataset_schema.py`

---

## 1. Hardened `SplitFirewall` Controls

1. **Recursive Privileged-Key Rejection:** `_recursive_find_forbidden_keys()` traverses nested `dict`, `list`, and `tuple` payloads to reject any occurrence of `PRIVILEGED_KEYS`.
2. **Explicit Model-Input Allowlist:** `MODEL_INPUT_ALLOWLIST` rejects any unknown or unapproved key in `observables`.
3. **Array Payload Validation:** Rejects empty or non-finite (`NaN`/`Inf`) NumPy arrays.
4. **Hash Verification Before Consumption:** `filter_inputs_for_model(..., expected_obs_sha256=...)` verifies SHA-256 before returning inputs.
5. **Group-Based Split Isolation:** `assign_grouped_splits()` groups episodes by `group_id` (`counterfactual_pair_id`) so paired counterfactuals never split across `train`/`val`/`calib`/`test`.
6. **Duplicate Detection & Locked Splits:** `validate_manifest_records()` rejects duplicate `episode_id`s; `calib` and `test` remain blocked by default (`allow_calib=False`, `allow_test=False`).
