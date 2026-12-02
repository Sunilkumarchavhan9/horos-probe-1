# HOROS PROBE-1 — P63.2.1 Benchmark Integrity Hotfix Report

**Branch:** `fix/probe1-p6321-integrity-review`  
**Base (`origin/main`):** `c05fddf0cbf8ecd91c540bcca3b58575beb54948`  
**Governance State:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

## 1. PR #62 Findings Resolved (18 Major + 8 Minor)

1. **Quarantine & Archive Safety (`hcttn_benchmark.py`):** `audit_dataset()` checks `is_compromised_holdout_path()` and `is_compromised_holdout_file_content()` before the first `np.load` open, propagates `CompromisedHoldoutError`/`HoldoutIneligibleError` as fatal, and isolates per-file decode errors (`ARCHIVE_READ_ERROR`).
2. **History-Window Correctness (`hcttn_benchmark.py`, `hctt_n_evaluator.py`):** `run_read_only_benchmark()` enforces `window_mode="strict_unpadded"` and rejects any batch with `not np.all(hist_mask)`. `HCTTNReadOnlyEvaluator.evaluate_model()` rejects invalid/left-padded `hist_mask` rows. `hctt.py` remains untouched.
3. **Split & Seed Integrity (`hcttn_benchmark.py`, `hcttn_dataset.py`):** `HCTTNDataset` checks `allowed_sample_ids - seen_ids` unconditionally (even with `task_filter`). `audit_dataset()` parses seeds from list-of-dicts splits and reports `seed_overlap_status = "NOT_CHECKED"` (`seed_overlap_count = None`) when `< 2` partitions provide seeds. `run_read_only_benchmark()` requires verified `split_sample_ids` bound to the evaluation split for real runs.
4. **Checkpoint Integrity (`hcttn_benchmark.py`):** `_verify_model_matches_checkpoint()` loads the checkpoint `state_dict` and verifies exact weight equality against `model.state_dict()` before permitting `TRAINED_CHECKPOINT_EVALUATION`.
5. **Full-Dataset Aggregation & Manifest Identity (`hcttn_benchmark.py`):** Aggregates sufficient statistics across all batches (never `last_batch_metrics`), materializes windows in bounded `batch_size` chunks (`batch_size > 0` enforced), and includes `window_mode`, `history_horizon`, `future_horizon`, `horizons`, and `evaluated_windows` in `manifest_sha256`.
6. **Dataset & Collator Validation (`hcttn_dataset.py`):** Rejects 1 or 2 active contacts (allowing 0 or 3–5), validates `sample_id`/`task` as scalar strings, rejects nonpositive `history_horizon`/`future_horizon`, validates mask values before `bool` cast, and preserves probing features in mixed batches via model default priors.
7. **Target-Loader Integrity (`hcttn_target_loader.py`, `hcttn_benchmark.py`):** Imports `Tuple`, binds `manifest_verified` to actual target-file SHA-256 verification, validates integral labels and `{0,1}` masks before casting, enforces `episode_length` against the joined episode and `len(sample_ids) == len(anchor_steps)`, preserves mixed-batch supervision via `NaN`/`-1`/`False` without zero-padding truth, and never infers target availability from contact tokens.
8. **Nested Report Validation (`hcttn_benchmark.py`):** `_validate_nested_report()` recursively rejects forbidden keys and non-aggregate types at every nesting level.

## 2. Exact Test Results (WSL2 Ubuntu-22.04, Python 3.10.12)

- **Focused P63.2 + P63.2.1 (`test_p63_2_hcttn_data_pipeline.py` + `test_p63_2_1_integrity_review.py`):** `16 passed in 2.12s`.
- **Combined P62 + P63 Regression Suite:** `105 passed in 6.77s`.
- **Full `Research-002/tests` Suite (`/tmp/horos-p6321-run`, cleaned up after run):** `735 passed, 6 failed, 1 warning in 180.69s (0:03:00)`. The 6 failures are the known pre-existing local WSL2 / Python 3.10.12 / `cryptography 3.4.8` environment failures (`test_p39_stage3_pilot.py::test_saved_episode_modes_belong_to_contact_mode_enum`, `test_p55_stage37c3_adversarial_validation.py::test_01_worker_identity_and_privilege_escalation_denial`, `test_p55_stage37c3_adversarial_validation.py::test_03_vault_invisibility_via_symlink_and_procfs`, `test_p56_stage37c4_cross_runtime_acceptance.py::test_11_comprehensive_vault_isolation_multi_route`, `test_p57_stage37c5_attestation_trust_closure.py::test_02_signature_tampering_and_public_key_substitution`, `test_p57_stage37c5_attestation_trust_closure.py::test_11_actual_protected_target_access_through_procfs`).
