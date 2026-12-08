# HCTT-256 Experiment 2 Preflight & Implementation Report

**Status:** `HCTT256_EXPERIMENT2_IMPLEMENTATION_READY_PENDING_HUMAN_AUTHORIZATION`  
**Branch:** `research/probe1-hctt256-exp2-objective-redesign`  
**Base Commit:** `7a99641e2048f453ab030d91e948dd8f5c0acad0`

## 1. Implementation Status
- Candidate objective implemented in [losses_v2.py](file:///C:/projects/horos-probe-1/Research-002/src/world_model_vnext/losses_v2.py) (`HCTTObjectiveV2Config`, `HCTTMultiObjectiveLossV2`, `TaskChannelStats`, `TrainOnlyNormalizationStats`, `compute_train_only_task_stats`, `compute_train_only_class_weights`).
- Original v1 objective ([losses.py](file:///C:/projects/horos-probe-1/Research-002/src/world_model_vnext/losses.py)), `LOCKED_HCTT_CONFIG`, v1 checkpoints (`best.pt`/`last.pt`), and v1 consumed authorization remain untouched.

## 2. Fingerprints
- `candidate_config_sha256`: `c4db70298c5d1f9c14d367087a8e36f4aac20c27611a628f41c5419a8d291879`
- `objective_v2_sha256`: `f20ec5982bd440ec3688f35cdd060a916420a7ce47fd948a946af1b01abcc2d7`

## 3. Synthetic & Regression Test Results
- **Command:** `python -m pytest -p no:cacheprovider ...`
- **Observed Result:** **`55 passed in 25.52s`** (0 failed, 0 skipped) across `test_hctt256_objective_v2.py` (synthetic tensors/fixtures only), `test_hctt256_diagnostic.py`, `test_hctt256_training_prep.py`, `test_hctt256_scoped_training_auth.py`, `test_p62_variable_contact_world_model.py`, `test_p63_1_hcttn_evaluator.py`, and `test_p63_2_hcttn_data_pipeline.py`.

## 4. Outstanding Blockers Before Experiment 2 Execution
1. Human governance sign-off & new single-run scoped authorization artifact for `hctt256_stage3_exp2_objective_v2` (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, `approval_status = "UNAPPROVED_CANDIDATE"`).
2. Wiring `HCTTExperimentTrainer` to compute `TrainOnlyNormalizationStats` + `compute_train_only_class_weights` strictly from `train_ds` when authorized Experiment 2 launches.
