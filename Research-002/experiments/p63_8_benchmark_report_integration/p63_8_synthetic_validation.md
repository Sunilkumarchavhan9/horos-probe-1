# P63.8 — Synthetic Validation Report

**Test Suite:** `Research-002/tests/test_p63_8_benchmark_report_integration.py`  
**Fixture Policy:** 100% synthetic in-memory fixtures (`_SyntheticTemporalDataset`, `_SyntheticTargetLoader`, untrained `HCTTWorldModel`). Zero real datasets, checkpoints, or holdout files accessed.

| Test Function | Coverage |
|---|---|
| `test_end_to_end_non_holdout_report_integration_and_schema` | End-to-end `evaluate_hctt` -> `contact_mode_bootstrap` -> `verify_redacted_benchmark_output`; verifies all 22 keys, `n_episodes=4`, `n_timesteps=80`, `n_unique_source_clusters=4`, absent mode `4` disclosure, point-estimate parity, and bound ordering |
| `test_deterministic_reproducibility_of_integrated_report` | Exact equality of `contact_mode_bootstrap` across repeated calls with identical `bootstrap_seed` |
| `test_malformed_or_missing_metadata_rejected_explicitly` | Missing `sample_id` or whitespace `regime` raises `ContractViolationError` without silent fallback |
| `test_redacted_report_validator_rejects_incomplete_or_leaked_bootstrap` | `verify_redacted_benchmark_output` rejects missing `lcb95` or leaked `sample_id` |
| `test_holdout_and_training_governance_locks_preserved` | Confirms `TRAINING_PERMITTED == 0`, `EXECUTION_AUTHORIZED == 0`, `contact_mode_macro_f1_min == 0.85`, `HCTTTrainingRunner.train()` locked, and `CompromisedHoldoutError` enforcement |
