# P63.9 — Synthetic Adversarial Validation Report

**Test Suite:** `Research-002/tests/test_p63_9_statistical_provenance_adversarial.py`  
**Fixture Policy:** Synthetic in-memory fixtures only. Zero real HOROS datasets, checkpoints, models, or holdout files accessed.

| Requirement (1–15) | Test Function | Verified Behavior |
|---|---|---|
| 1 & 3. Duplicate `canonical_episode_id` & different `sample_id`s aliasing same canonical episode | `test_1_and_3_duplicate_canonical_id_across_sample_ids_rejected` | `build_episode_records_from_target_loader` raises `ContractViolationError` |
| 2. Duplicate `sample_id`s | `test_2_duplicate_sample_ids_in_episode_records_rejected` | `validate_episode_records` raises `ContractViolationError` |
| 4. Different seeds sharing `provenance_hash` | `test_4_different_seeds_sharing_provenance_hash_rejected` | `build_episode_records_from_target_loader` raises `ContractViolationError` |
| 5. Repeated windows from one episode | `test_5_repeated_windows_from_one_episode_produce_single_episode_record` | Two windows from `only_sid` produce `n_episodes=1`, `n_unique_source_clusters=1`, `n_timesteps=40` |
| 6. Multiple episodes sharing `source_cluster_id` | `test_6_multiple_episodes_sharing_source_cluster_rejected` | `validate_cluster_independence` raises `ContractViolationError` |
| 7. Missing/inconsistent provenance metadata | `test_7_missing_or_inconsistent_provenance_metadata_rejected` | Empty `provenance_hash` raises `ContractViolationError` |
| 8–12. Unequal lengths, rare/absent modes, malformed strata, determinism, quantile correctness | `test_8_to_12_unequal_lengths_rare_absent_strata_repro_quantiles` | Zero-support disclosure, linear 5th-percentile parity, bit-identical replicates, empty stratum rejection |
| 13–15. Report schema, leakage rejection, governance locks | `test_13_to_15_schema_leakage_and_governance_locks` | `REQUIRED_STATISTICAL_REPORT_KEYS`, `episode_ids` leakage rejection, `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0` |
