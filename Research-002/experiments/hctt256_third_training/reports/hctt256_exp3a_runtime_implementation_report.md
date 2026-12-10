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
