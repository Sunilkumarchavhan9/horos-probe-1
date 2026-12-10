# HOROS PROBE-1 — HCTT-256 Experiment 3A Runtime Implementation Report

**Final Disposition:** `IMPLEMENTATION_READY_FOR_READ_ONLY_PREFLIGHT`  
**Branch:** `research/probe1-exp3a-runtime-implementation`  
**Experiment ID:** `hctt256_stage3_exp3a_unit_invariant_state_scaling_v2`  
**Authorization ID:** `AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-01`  
**Normalization Schema:** `hctt256_train_only_norm_v1.3_unit_invariant_state`

---

## 1. Summary of Runtime Changes

1. **`Research-002/src/world_model_vnext/losses_v2.py`:**
   - Added `compute_bounded_relative_group_scales()` implementing `reference_std(G) = median(train_std[j] for j in G if train_std[j] > 1e-9)` and `effective_scale[i] = reference_std(G) * clip(train_std[i] / reference_std(G), 0.25, 4.0)` with fail-closed validation against omitted, duplicate, invalid, or all-static physical groups.
   - Extended `TaskChannelStats` with `effective_state_scales`, `group_reference_stds`, and `scaling_policy_sha256` while preserving Experiment 2's `stats_sha256` unchanged when `effective_state_scales is None`.
   - Updated `HCTTMultiObjectiveLossV2._compute_channel_dynamics_loss()` so Experiment 3A's positive effective state scales are never clamped by `min_channel_std = 0.001` or `min = 1e-6`, preserving exact unit invariance while leaving wrench normalization untouched.
   - **Dependent Uncertainty Note:** `compute_uncertainty_and_reliability()` derives state error and state uncertainty from `state_dyn` outputs; therefore, changing state-channel scaling changes the numerical values of `state_uncertainty` and `prediction_reliability` targets while preserving all configured objective weights (`0.1`).
2. **`Research-002/src/world_model_vnext/scoped_training_auth_v2.py`:**
   - Preserved `SCOPED_V2_AUTHORIZATION_ID` and `verify_scoped_training_authorization_v2()` unchanged for Experiment 2.
   - Added `generate_pending_authorization_exp3a()`, `validate_pending_authorization_exp3a_structure()`, and `verify_scoped_training_authorization_exp3a()` enforcing `AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-01`, `hctt256_stage3_exp3a_unit_invariant_state_scaling_v2`, `hctt256_train_only_norm_v1.3_unit_invariant_state`, isolated paths, `40/32/3402026` schedule, cross-mode isolation, TOCTOU checks, and atomic consumption.
3. **`Research-002/src/world_model_vnext/trainer.py`:**
   - Updated `HCTTTrainingConfig.from_json()` to validate `state_channel_scaling_policy` and always bind canonical `candidate_config_sha256`.
   - Updated `compute_train_only_normalization_bundle()`, `prepare_v2_statistics()`, `assert_training_authorized()`, and `save_checkpoint()` to pass and persist Experiment 3A scaling metadata without altering Experiment 2 behavior.

---

## 2. Canonical Configuration Fingerprints

- **Raw Configuration File SHA-256:** `c3ed29a1e5224c7bdf4d4955fd57d42e26afa72d38fc8f6e4f2dab6ef193babd`
- **Canonical `candidate_config_sha256`:** `ba6bac61db088b8c2eef5896b032259a22beeb4f2555bd495f07a61b19eac85a`
- **Resolved Runtime Configuration SHA-256:** `6ae3d63a9f44b6a7a4d6e911573de5e1f7854d6219729f6cc721ace692119edd`
- **Objective SHA-256:** `9e51f86b800c23bb30667c30a0037422076aa51c734b22056157b1557bc6641b`

---

## 3. Synthetic Verification Results (Zero Production Data)

```powershell
$env:PYTHONPATH='C:\projects\horos-probe-1\Research-002\src;C:\projects\horos-probe-1\Research-002'
python -m pytest Research-002/tests/test_hctt256_exp3a_unit_scaling_and_auth.py Research-002/tests/test_hctt256_exp2_resume_final_hardening.py Research-002/tests/test_hctt256_exp2_resume_implementation.py Research-002/tests/test_hctt256_exp2_parent_init_qualification.py Research-002/tests/test_hctt256_objective_v2.py Research-002/tests/test_hctt256_scoped_training_auth.py -q
```

- **Result:** `53 passed, 13 warnings in 6.81s` (0 failures, 0 skipped).

---

## 4. Governance & Next Step

- `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`.
- Zero training, backpropagation, optimizer updates, checkpoint mutation, authorization approval/consumption, or protected-split access occurred.
- Existing out-of-repo `hctt256_exp3a_unit_scaling_01.pending.json` was left untouched; after this PR merges, a fresh pending authorization must be generated with `canonical_candidate_config_sha256` (`ba6bac61...`).

---

## 5. Post-Merge Corrective Update (`research/probe1-exp3a-post-merge-corrective`)

Following PR #101 (`ecd79b5553df3e7fd8ae2b0b23a657c22d20ce93`), two correctness fixes were applied:

1. **Unit-Invariant Active-Channel Selection (`active_std_eps = 0.0`):**
   - `compute_bounded_relative_group_scales()` and `compute_train_only_task_stats()` in `losses_v2.py` now default to `active_std_eps = 0.0` (`std > 0.0` defines active channels), eliminating unit-dependent active-channel membership changes across arbitrary positive scale conversions while rejecting all-static groups (`std <= 0.0`).
   - Added new frozen configuration version `Research-002/experiments/hctt256_third_training/design/hctt256_exp3a_training_config_frozen_v2.json` (`normalization_schema_version = "hctt256_train_only_norm_v1.4_unit_invariant_state"`), preserving `hctt256_exp3a_training_config_frozen.json` unchanged:
     - **Raw File SHA-256:** `b99cca1bdecae2f4fd3e55303e99fee6b7e46b58b660a42062c82c92d79096f2`
     - **Canonical `candidate_config_sha256`:** `ae1634ff2fcc71ad64b0a3dfaa5cf095d4419047b43111300c9bf99b2bf99175`
     - **Resolved Runtime SHA-256:** `a7561aaea5c9e954a444ae1e2a3baad53a22545c0d238930c9f2eb7102efb7b5`
     - **Objective SHA-256:** `9e51f86b800c23bb30667c30a0037422076aa51c734b22056157b1557bc6641b`
2. **Mandatory Frozen Parent Checkpoint Initialization (`initialize_from`):**
   - `HCTTExperimentTrainer.train()` in `trainer.py` now requires a non-null `initialize_from` path for fresh Experiment 3A training before consuming the single-run authorization, verifying SHA-256 against `parent_checkpoint_sha256`, architecture compatibility, and `model_state_dict`, and recording `verified_parent_checkpoint_sha256`.
3. **Updated Synthetic Verification:** `56 passed, 13 warnings in 6.62s` (0 failures, 0 skipped). See `Research-002/experiments/hctt256_third_training/reports/hctt256_exp3a_post_merge_corrective_review.md`.
