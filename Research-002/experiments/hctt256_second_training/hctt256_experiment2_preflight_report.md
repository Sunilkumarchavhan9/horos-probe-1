# HCTT-256 Experiment 2 Preflight & Integration Hardening Report

**Status:** `HCTT256_EXPERIMENT2_INTEGRATION_HARDENING_PENDING_QUALIFICATION`  
**Branch:** `research/probe1-hctt256-exp2-integration-hardening`  
**Base Commit:** `099d347daeaa0e3a13802c6c279a28d4cb2d9bed`

## 1. Implementation Changes

- [Research-002/src/world_model_vnext/trainer.py](../../src/world_model_vnext/trainer.py):
  - Hardened `HCTTTrainingConfig.from_json()` to strictly parse and validate nested Experiment 2 sections (`objective_v2`, `task_sampler`, `training_schedule`, `splits`, `normalization`, `output_dir`, `checkpoint_dir`, `parent_checkpoint_sha256`).
  - Added path-isolation guard rejecting any Experiment 2 `output_dir` or `checkpoint_dir` overlapping `hctt256_first_training`.
  - Added SHA-256-verified weights-only `initialize_from_parent_checkpoint()` (`--initialize-from`) separate from strict same-run `load_checkpoint()` (`--resume`).
  - Hardened v2 `save_checkpoint()` / `load_checkpoint()` to require prepared `normalization_stats` and `class_weights` and verify `config_sha256`, `objective_sha256`, `arch_config_sha256`, `task_sampler_sha256`, `parent_checkpoint_sha256`, `normalization_stats_sha256`, and `class_weights_sha256`.
  - Fixed `preflight_verify()` to execute the v2 `prepare_v2_statistics()` + `_compute_losses(task=...)` path.
- [Research-002/src/world_model_vnext/losses_v2.py](../../src/world_model_vnext/losses_v2.py):
  - Fixed `compute_train_only_class_weights()` water-filling projection to track cumulative saturated classes and enforce `float32` cap (`max(weights) <= cap`) strictly.
- [Research-002/src/world_model_vnext/evaluator.py](../../src/world_model_vnext/evaluator.py):
  - Separated `v2_uncertainty_metrics` (`state_uncertainty_physical`, `wrench_uncertainty_physical`, `state_uncertainty_normalized`, `wrench_uncertainty_normalized`) from legacy `ood_auroc` (`legacy_v1_pred_uncertainty_total_step1`).
- [Research-002/src/world_model_vnext/scoped_training_auth_v2.py](../../src/world_model_vnext/scoped_training_auth_v2.py) & [hctt256_experiment2_scoped_training_authorization.json](hctt256_experiment2_scoped_training_authorization.json):
  - Added independent v2 scoped authorization (`approval_status = "PENDING_HUMAN_APPROVAL"`).
- [Research-002/scripts/train_hctt256.py](../../scripts/train_hctt256.py):
  - Added `--initialize-from` CLI option.

## 2. Fingerprints & Governance

- `candidate_config_sha256`: `27aa3c73d28d46b72633669f11ac0f8b50352f15a6c36edc54ec86d702b9afd4`
- `resolved_runtime_config_sha256`: `b6636370015e0b01d78efa21c74a619b4c250f11e15fc6b93293bff7e2f5f7d6`
- `objective_v2_sha256`: `ecde6ba912e83e5aae6fa4a49a50c4e4d0928994edb226c4e467c7ec1e8a5b95`
- `auth_spec_sha256`: `aeb519d3e9a0f92844135e85ca086eb58ef2e4c27ded5fce465f0b55065d45e7`
- Governance: `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, `approval_status = "PENDING_HUMAN_APPROVAL"` (Experiment 1 consumed authorization untouched).

## 3. Exact Test Command & Results (Synthetic / Mocked Only)

```powershell
$env:PYTHONPATH='Research-002/src;Research-002'; python -m pytest -p no:cacheprovider Research-002/tests/test_hctt256_exp2_integration_hardening.py Research-002/tests/test_hctt256_objective_v2.py Research-002/tests/test_hctt256_scoped_training_auth.py Research-002/tests/test_hctt256_diagnostic.py -q
```

- **Selected Test Files:** `test_hctt256_exp2_integration_hardening.py`, `test_hctt256_objective_v2.py`, `test_hctt256_scoped_training_auth.py`, `test_hctt256_diagnostic.py`.
- **Result:** **`24 passed in 4.18s`** (0 failed, 0 skipped; synthetic tensors, temporary files, and mocked datasets only — zero production data loaded).

## 4. Remaining Blockers Before Production Preflight / Training

- Human approval of [hctt256_experiment2_scoped_training_authorization.json](hctt256_experiment2_scoped_training_authorization.json).
- Authorized read-only production preflight (`train_hctt256.py --config ... --preflight-only`) prior to any Experiment 2 training run.
