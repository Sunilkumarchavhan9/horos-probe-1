# P63.7 — Synthetic Integration Validation Report

**Test Suite:** `Research-002/tests/test_p63_7_evaluator_integration.py`  
**Fixture Policy:** Synthetic in-memory episodes only. No real HOROS datasets, checkpoints, inference, training, or holdout files were accessed.

| Test Function | Requirement Covered |
|---|---|
| `test_evaluator_wrapper_integration_and_point_estimate_parity` | `HCTTReadOnlyEvaluator.evaluate_mode_bootstrap` matches `_compute_multiclass_f1` `macro_f1_all_5` |
| `test_fixed_class_ordering_and_contract_consistency` | `[0, 1, 2, 3, 4]` ordering, `OPERATIONAL_MODE_NAMES`, and `(5, 5)` confusion matrix alignment |
| `test_source_cluster_validation_through_evaluator_wrapper` | `source_cluster_id` uniqueness and duplicate-cluster rejection through `HCTTReadOnlyEvaluator` |
| `test_reproducible_bootstrap_output_and_structured_completeness` | Deterministic output equality & presence of all 24 required report keys |
| `test_invalid_wrapper_arguments_rejected` | Mutually exclusive and empty wrapper arguments fail with `ContractViolationError` |
| `test_backward_compatibility_and_governance_locks_preserved` | `TRAINING_PERMITTED == 0`, `EXECUTION_AUTHORIZED == 0`, `contact_mode_macro_f1_min == 0.85`, `HCTTTrainingRunner.train()` locked, and all 5 `HCTTReadOnlyEvaluator` methods present |
