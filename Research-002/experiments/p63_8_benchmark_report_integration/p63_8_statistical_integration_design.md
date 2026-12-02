# P63.8 — Statistical Integration Design

**Base Commit:** `21d0f71e25e020886bca2c82f05c252f72326f9e` (`origin/main`)  
**Modules:** `Research-002/src/world_model_vnext/evaluator.py`, `statistical_bootstrap.py`, `target_loader.py`

---

## 1. Data Flow in `evaluate_hctt` (Non-Holdout Path)

1. `self.verify_dataset_eligibility(dataset, self.target_loader)` enforces quarantine & holdout-ineligibility checks.
2. For each batch yielded by `dataset.iter_homogeneous_batches(batch_size=batch_size, shuffle=False)`:
   - `batch["sample_ids"]` is aligned 1:1 with batch rows; mismatched lengths raise `ContractViolationError`.
   - Valid future timesteps (`f_mask[b_i] & (t_modes[b_i] >= 0)`) are appended per `sid = str(raw_sid)` into `episode_mode_buffers[sid]`.
3. `HCTTReadOnlyEvaluator.build_episode_records_from_target_loader(episode_mode_buffers, self.target_loader)`:
   - Looks up `AuditEpisodeTargets` in `target_loader.targets_by_sample_id[sid]`.
   - Fails explicitly (`ContractViolationError`) if `sid` is missing or if `task`, `stratum`, `regime`, or `seed` is missing/empty/invalid. Never invents metadata.
   - Constructs predeclared metadata stratum `f"{task}:{stratum}:{regime}"` (never derived from `y_true` or `y_pred`).
   - Sets `source_cluster_id = f"seed:{int(seed)}"`.
4. `self.evaluate_mode_bootstrap(records=episode_records, n_bootstrap=bootstrap_replicates, seed=bootstrap_seed)` computes `contact_mode_bootstrap`.
5. `verify_redacted_benchmark_output(report)` validates the complete report before returning.

---

## 2. Holdout & Authorization Guarantees

- `evaluate_final_holdout` is untouched and remains gated by `DurableHoldoutLock`, `IsolatedInferenceWorker`, and `verify_signed_evaluation_manifest`.
- `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0` remain enforced.
