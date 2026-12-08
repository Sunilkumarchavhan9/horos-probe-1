# HCTT-256 Experiment 2 — Final Training Authorization, Reproducibility & Safety Audit

**Milestone:** `HCTT256_EXP2_FINAL_TRAINING_AUTHORIZATION_AUDIT`  
**Experiment ID:** `hctt256_stage3_exp2_objective_v2_1`  
**Parent Experiment ID:** `hctt256_stage3_first_training_v1`  
**Date (UTC):** 2026-12-08  
**Audit Status:** **AUDIT COMPLETE — READY FOR SEPARATE HUMAN APPROVAL DECISION (TRAINING NOT STARTED)**

---

## 1. Current `main` Commit & Audit Branch

- **Repository:** `Sunilkumarchavhan9/horos-probe-1`
- **Base `origin/main` Commit:** `efdc20c3fd0a5e8b9316d303d4d05f89c1aae24c` (includes PR #89 integration hardening & PR #90 parent-initialized preflight qualification)
- **Audit Branch:** `research/probe1-hctt256-exp2-final-auth-audit` (branched from `origin/main` without modifying `main`)

---

## 2. Authorization Artifact Fingerprint & Status

- **Path:** `Research-002/experiments/hctt256_second_training/hctt256_experiment2_scoped_training_authorization.json`
- **Authorization ID:** `AUTH-HCTT256-STAGE3-EXP2-OBJECTIVE-V2-1`
- **`spec_sha256`:** `aeb519d3e9a0f92844135e85ca086eb58ef2e4c27ded5fce465f0b55065d45e7`
- **`integrity_sha256`:** `dcde6205ad74e850a3fd4d1c4ffc55f14de41591c9e5b20349b699ef7b6935fb`
- **Current Status:** `approval_status = "PENDING_HUMAN_APPROVAL"`, `approver_identity = null`, `consumed = false`, `consumed_at_utc = null`
- **Global Governance Flags:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`

---

## 3. Candidate, Runtime & Objective Fingerprints

- **Candidate Config Path:** `Research-002/experiments/hctt256_second_training/hctt256_experiment2_config_candidate.json`
- **`candidate_config_sha256`:** `27aa3c73d28d46b72633669f11ac0f8b50352f15a6c36edc54ec86d702b9afd4`
- **Resolved Runtime Config (`config_sha256`):** `b6636370015e0b01d78efa21c74a619b4c250f11e15fc6b93293bff7e2f5f7d6`
- **Objective v2.1 (`objective_v2_sha256`):** `ecde6ba912e83e5aae6fa4a49a50c4e4d0928994edb226c4e467c7ec1e8a5b95`

---

## 4. Parent Checkpoint Fingerprint

- **Parent Checkpoint Path:** `Research-002/experiments/hctt256_first_training/checkpoints/v1/best.pt`
- **Parent Checkpoint SHA-256:** `66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`

---

## 5. Dataset Split Fingerprints

- **`train_split_sha256` (700 episodes):** `9c834469db58b35a00e7ecfbe1de47f01c2fb8208d3df4619ae110e735eb0a05`
- **`val_split_sha256` (100 episodes):** `abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e`
- **Protected Splits:** Calibration, test, and final-holdout payloads and privileged targets remain excluded via strict allowlist enforcement (`allowed_sample_ids`).

---

## 6. Authorization Binding Audit & Fixes Applied

Audit of `Research-002/src/world_model_vnext/scoped_training_auth_v2.py` and `Research-002/src/world_model_vnext/trainer.py` identified and closed the following binding gaps:

1. **Added explicit runtime binding validation in `verify_scoped_training_authorization_v2()`** for previously unverified spec fields:
   - `candidate_config_sha256` (verified both in `HCTTTrainingConfig.from_json()` and against the authorization artifact)
   - `objective_version` (`hctt256_objective_v2.1`)
   - `task_sampler_version` (`hctt256_task_balanced_sampler_v1.0`)
   - `normalization_schema_version` (`hctt256_train_only_norm_v1.1`)
   - Activation window check: `created_at_utc <= now < expires_at_utc`
2. **Preserved full binding coverage** across `authorization_id`, `experiment_id`, `model_identifier`, `resolved_runtime_config_sha256`, `parent_checkpoint_sha256`, `train_split_sha256`, `val_split_sha256`, `max_epochs`, requested `epochs`, `batch_size`, `seed`, `objective_v2_sha256`, `output_dir`, `checkpoint_dir`, `permitted_entry_point`, `single_run_only`, `approval_status`, `approver_identity`, and `consumed`.
3. **Global-flag interaction:** `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0` remain untouched; `EXECUTION_AUTHORIZED != 0` is rejected by `verify_scoped_training_authorization_v2()` so no global-flag bypass exists.

---

## 7. Single-Use Authorization Lifecycle

Audit of `HCTTExperimentTrainer.train()` found that `mark_authorization_consumed()` was previously called **before** `initialize_from_parent_checkpoint()` / `load_checkpoint()`, risking premature token consumption if parent initialization failed. This has been fixed in `trainer.py` and `scoped_training_auth_v2.py` to enforce the exact lifecycle:

1. Verify approved v2 scoped authorization (`assert_training_authorized()`).
2. Verify config and dataset split SHA-256 fingerprints and load allowlisted `train`/`val` datasets (`load_verified_datasets()`).
3. Prepare train-only normalization statistics and class weights (`prepare_v2_statistics()`).
4. Verify and load parent checkpoint weights (`initialize_from_parent_checkpoint()`) or checkpoint restoration (`load_checkpoint()`).
5. Atomically consume the one-run v2 authorization via `mark_authorization_v2_consumed()` (using an exclusive `.consume.lock` file, double-consumption check, and atomic `os.replace` update).
6. Begin the authorized training epochs.

---

## 8. Parent Initialization Audit

- `initialize_from_parent_checkpoint()` enforces mandatory SHA-256 verification against `parent_checkpoint_sha256` (`66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`) and exact `HCTTArchitectureConfig == LOCKED_HCTT_CONFIG` match.
- Loads `model_state_dict` only: Experiment 1 optimizer, scheduler, RNG state, epoch, and `global_step` are **not** restored; Experiment 2 starts fresh at epoch `0`, `global_step = 0`.
- Experiment 1 `best.pt` and `last.pt` remain untouched.

---

## 9. Output & Checkpoint Isolation

- **Experiment 2 Output Directory:** `Research-002/experiments/hctt256_second_training/runs/v2_1`
- **Experiment 2 Checkpoint Directory:** `Research-002/experiments/hctt256_second_training/checkpoints/v2_1`
- `HCTTTrainingConfig.__post_init__()` rejects any `hctt256_first_training` path in Experiment 2 `output_dir` or `checkpoint_dir`.
- Expected post-run outputs: `best.pt`, `last.pt`, `training_report.json` (with `history`, per-epoch metrics, `val_evaluation`, and `fingerprints`). Neither directory has been created during this audit.

---

## 10. Exact Resolved Training Schedule

Verified from `HCTTTrainingConfig.from_json("Research-002/experiments/hctt256_second_training/hctt256_experiment2_config_candidate.json")`:

- **Experiment:** `hctt256_stage3_exp2_objective_v2_1`
- **Objective:** `hctt256_objective_v2.1` (`v2`)
- **Model:** `HOROS-WM-vNext-alpha` (HCTT-256, `5,440,353` parameters)
- **Seed:** `3402026`
- **Maximum Epochs:** `40` | **Batch Size:** `32`
- **Learning Rate:** `0.0003` | **Minimum LR:** `0.00001` | **Weight Decay:** `0.01`
- **Warmup Epochs:** `3` | **Gradient Clip Norm:** `1.0` | **Early Stopping Patience:** `8`
- **Task Sampler:** `oversample_smaller` (`target_task_update_ratio = 1.0`)
- **Maximum Optimizer Updates (before early stopping):** `658` balanced batches/epoch $\times$ `40` epochs = **`26,320` updates** (`329` `compliant_prelift` + `329` `peg_in_hole` steps/epoch).

---

## 11. Future Full-Validation Scientific Evaluation Protocol

### A. Authorized Training Execution
- Initialize weights-only from `Research-002/experiments/hctt256_first_training/checkpoints/v1/best.pt`.
- Optimize `hctt256_objective_v2.1` exclusively on the Stage 3 `train` split (700 episodes) with task-balanced batches (`658` steps/epoch).
- Evaluate every epoch on the Stage 3 `val` split (100 episodes) for early stopping (`patience=8`) and `best.pt` selection, saving `best.pt`, `last.pt`, and epoch-level objective breakdowns.

### B. Full Stage 3 Validation Evaluation (Post-Training)
Evaluate the selected `best.pt` on the complete Stage 3 `val` split (`100` episodes, `2,500` windows), stratified separately for **`compliant_prelift`** and **`peg_in_hole`**, using identical validation episodes/windows to compare against:
- Experiment 1 HCTT-256 (`v1/best.pt`)
- B1 (deterministic baseline), B2 (probabilistic baseline), B3 (ensemble baseline)

Required metrics per task:
- State MSE and RMSE (multi-horizon); Wrench MSE and RMSE
- Operational mode macro-F1 and per-class F1
- Friction identification ($R^2$, RMSE) and mass identification ($R^2$, RMSE where target variance is non-degenerate, i.e., `compliant_prelift`; `peg_in_hole` mass is constant `0.35 kg`)
- Uncertainty and prediction-reliability metrics, plus OOD metrics with explicit uncalibrated-uncertainty caveats (no calibrated-uncertainty claims prior to separate calibration).

### C. Protected Splits
- `calib`, `test`, and final-holdout data must **not** be used for training or model selection. Calibration requires a separate future authorization; final holdout evaluation remains blocked.

---

## 12. Synthetic Test Commands & Results (Zero Production Data)

```powershell
$env:PYTHONPATH='C:\projects\horos-probe-1\Research-002\src;C:\projects\horos-probe-1\Research-002'
python -m pytest Research-002/tests/test_hctt256_exp2_final_auth_audit.py Research-002/tests/test_hctt256_exp2_parent_init_qualification.py Research-002/tests/test_hctt256_exp2_integration_hardening.py Research-002/tests/test_hctt256_objective_v2.py Research-002/tests/test_hctt256_scoped_training_auth.py -q
```

- **Result:** `47 passed in 4.83s` (0 failures, 0 skipped; zero production data loaded).

---

## 13. Remaining Risks

- **Channel std floor (`0.001`):** `compliant_prelift` has `6/23` state channels and `3/6` wrench channels at the `0.001` floor (`peg_in_hole` has `2/15` state channels at the floor). Any large prediction drift on these channels during fine-tuning is amplified by $10^6\times$ in squared normalized error, so early epochs should be monitored via epoch-level component breakdowns.
- **Validation calibration:** Experiment 2 uncertainties remain uncalibrated until a separately authorized calibration phase is executed.

---

## 14. Confirmation of Zero Production Training

- Zero calls to `trainer.train()`, `loss.backward()`, `optimizer.step()`, or `scheduler.step()` were executed against production data.
- No checkpoints or run artifacts were created in `Research-002/experiments/hctt256_second_training/`.

---

## 15. Confirmation of Pending & Unconsumed Authorization

- `Research-002/experiments/hctt256_second_training/hctt256_experiment2_scoped_training_authorization.json` remains `approval_status = "PENDING_HUMAN_APPROVAL"`, `approver_identity = null`, `consumed = false`, `consumed_at_utc = null`.
- `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0` remain unchanged.
