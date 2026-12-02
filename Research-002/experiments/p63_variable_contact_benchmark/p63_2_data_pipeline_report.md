# HOROS PROBE-1 — P63.2 HCTT-N Data Adapter & Benchmark Execution Pipeline Report

**Branch:** `research/probe1-p632-hcttn-data-pipeline`  
**Governance State:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

## 1. Real Data Compatibility Audit

Audited `1,500` approved non-holdout episodes (`500` in `Research-002/experiments/stage35_production/prelift_long/` and `1,000` in `Research-002/experiments/stage3_production/`) against `stage34_episode_split_manifest.json` (`sha256: 6b34cd67029bb1fae6692b82a74571801797f7b84a89130955f6e8f3c7633c2d`), without accessing `final_holdout/`.

- **Episodes discovered:** `1,500` (`0` duplicate `sample_id`s)
- **Episodes accepted for HCTT-N:** `0` (`hcttn_compatible: false`)
- **Episodes rejected:** `1,500` (`ACTION_SCHEMA_MISMATCH+MISSING_CONTACT_TOKENS`)
- **Schemas observed:** `actions` in `{5D: 1,000, 6D: 500}`, `states` in `{15D: 500, 23D: 1,000}`, `contact_tokens_available_count: 0`, `per_contact_targets_available: false` (global 1D modes only).
- **Split integrity (`stage34_episode_split_manifest.json`, covering the 1,000 manifest-indexed Stage 3 episodes only; not the 500 `prelift_long` archives):** `train=700, val=100, calib=100, test=100`, `overlap_count=0`, `seed_overlap_status=NOT_CHECKED`.

Machine-readable audit: `Research-002/experiments/p63_variable_contact_benchmark/p63_2_data_compatibility_audit.json`.

## 2. Implemented Components

- **`Research-002/src/world_model_vnext/hcttn_dataset.py`:** `HCTTNEpisodeRecord`, `HCTTNDataset`, `HCTTNWindowIndex`, `HCTTNBatchCollator`, `validate_hcttn_episode`, `build_hcttn_temporal_windows`, `ActionSchemaMismatchError`. Enforces canonical `(T, 23)` states, `(T, 12)` actions, `(T, 6)` wrenches, `(T, 5, 21)` ContactToken v1.1.0, `(T, 5)` masks, 10-step causal history (`hist_actions[tau] = actions[tau-1]`), 20-step future actions, incremental `delta_state[k] = s_{t+k+1} - s_{t+k}`, and explicit rejection of 5D/6D actions without silently padding or manufacturing tokens.
- **`Research-002/src/world_model_vnext/hcttn_target_loader.py`:** `HCTTNAuditTargetLoader` and `HCTTNEpisodeTargets` joining separated supervision by opaque `sample_id`, preserving identifiability masks, never broadcasting global 1D modes, and never exposing seeds/privileged fields to inference.
- **`Research-002/src/world_model_vnext/hcttn_benchmark.py`:** `HCTTNBenchmarkRunner` (`audit_dataset`, `validate_dataset`, `run_read_only_benchmark`, `generate_benchmark_report`) with compromised-holdout rejection, split-disjointness checks, untrained-checkpoint refusal for real benchmarks, canonical SHA-256 manifests, and redacted aggregate reports.
- **`Research-002/src/world_model_vnext/__init__.py`:** Exports P63.2 symbols while keeping `dataset.py`, `target_loader.py`, and `hctt.py` untouched.

## 3. Verification Results (WSL2 Ubuntu-22.04, Python 3.10.12)

- **Focused P63.2 (`test_p63_2_hcttn_data_pipeline.py`):** `8 passed in 1.52s` (synthetic verification fixtures only; no empirical claims).
- **Combined P62 + P63 Regression Suite:** `97 passed in 5.78s`.
- **Full `Research-002/tests` Suite (`/tmp/horos-p632-run`, cleaned up after run):** `727 passed, 6 failed, 1 warning in 192.74s (0:03:12)`. The 6 failures are the known pre-existing local WSL2 / Python 3.10.12 / `cryptography 3.4.8` environment failures (`test_p39_stage3_pilot.py::test_saved_episode_modes_belong_to_contact_mode_enum`, `test_p55_stage37c3_adversarial_validation.py::test_01_worker_identity_and_privilege_escalation_denial`, `test_p55_stage37c3_adversarial_validation.py::test_03_vault_invisibility_via_symlink_and_procfs`, `test_p56_stage37c4_cross_runtime_acceptance.py::test_11_comprehensive_vault_isolation_multi_route`, `test_p57_stage37c5_attestation_trust_closure.py::test_02_signature_tampering_and_public_key_substitution`, `test_p57_stage37c5_attestation_trust_closure.py::test_11_actual_protected_target_access_through_procfs`).
