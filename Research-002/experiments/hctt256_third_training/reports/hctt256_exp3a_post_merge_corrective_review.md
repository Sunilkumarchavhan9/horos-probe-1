# HOROS PROBE-1 — HCTT-256 Experiment 3A Post-Merge Corrective Review

**Disposition:** `CORRECTIONS_READY_FOR_REVIEW`  
**Branch:** `research/probe1-exp3a-post-merge-corrective`  
**Base Commit:** `ecd79b5553df3e7fd8ae2b0b23a657c22d20ce93` (`horos-probe-1#101`)  
**Experiment ID:** `hctt256_stage3_exp3a_unit_invariant_state_scaling_v2`  
**Authorization ID:** `AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-01`  
**Normalization Schema:** `hctt256_train_only_norm_v1.4_unit_invariant_state`

---

## 1. Fix 1 — Unit-Invariant Active-Channel Selection

### Issue
In `Research-002/src/world_model_vnext/losses_v2.py`, `compute_bounded_relative_group_scales()` previously used an absolute threshold `active_std_eps = 1e-9` (`group_stds > active_std_eps`). Under an equivalent positive unit conversion (e.g., $\alpha = 0.001$), channels with $\sigma \in \{2\times 10^{-9}, 4\times 10^{-9}\}$ dropped below $10^{-9}$ (`[2e-12, 4e-12]`), altering active-channel membership, group median, and normalized residuals.

### Corrective Changes
1. **`Research-002/src/world_model_vnext/losses_v2.py`:**
   - Updated default `active_std_eps = 0.0` in `compute_bounded_relative_group_scales()` and `compute_train_only_task_stats()`.
   - Relaxed `active_std_eps` validation from `<= 0.0` to `< 0.0`, preserving `std > 0.0` as the active-channel criterion while treating exact-zero (`std == 0.0`) channels as static and continuing to reject all-static physical groups.
2. **`Research-002/src/world_model_vnext/scoped_training_auth_v2.py`:**
   - Updated `SCOPED_EXP3A_NORM_SCHEMA_VERSION` to `"hctt256_train_only_norm_v1.4_unit_invariant_state"`.
3. **`Research-002/experiments/hctt256_third_training/design/hctt256_exp3a_training_config_frozen_v2.json`:**
   - Created a new versioned frozen configuration with `active_std_eps: 0.0` and `normalization_schema_version: "hctt256_train_only_norm_v1.4_unit_invariant_state"`, preserving `hctt256_exp3a_training_config_frozen.json` and historical fingerprints intact.
   - **Raw File SHA-256:** `b99cca1bdecae2f4fd3e55303e99fee6b7e46b58b660a42062c82c92d79096f2`
   - **Canonical `candidate_config_sha256`:** `ae1634ff2fcc71ad64b0a3dfaa5cf095d4419047b43111300c9bf99b2bf99175`
   - **Resolved Runtime Configuration SHA-256:** `a7561aaea5c9e954a444ae1e2a3baad53a22545c0d238930c9f2eb7102efb7b5`
   - **Objective SHA-256:** `9e51f86b800c23bb30667c30a0037422076aa51c734b22056157b1557bc6641b`

---

## 2. Fix 2 — Mandatory Frozen Parent Checkpoint Initialization

### Issue
Fresh Experiment 3A training must never start from constructor-initialized random weights or consume the single-run authorization before verifying and loading the pinned v1 parent checkpoint (`66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221`).

### Corrective Changes
1. **`Research-002/src/world_model_vnext/trainer.py`:**
   - Added `_is_exp3a_config()` helper and updated `HCTTExperimentTrainer.train()` so fresh Experiment 3A training requires a non-null `initialize_from` path before authorization consumption.
   - `initialize_from_parent_checkpoint(initialize_from)` verifies the checkpoint SHA-256 against `parent_checkpoint_sha256`, verifies architecture compatibility, loads `model_state_dict`, and records `self.verified_parent_checkpoint_sha256`.
   - Any missing path, SHA-256 mismatch, or architecture mismatch fails closed before `mark_authorization_v2_consumed()` is called, leaving the authorization pending and unconsumed.
   - Existing Experiment 2 initialization and resume behavior remain unchanged.

---

## 3. Regression & Synthetic Test Verification

### Targeted Exp3A + Exp2 Suite
```powershell
$env:PYTHONPATH='Research-002;Research-002/src'
python -m pytest Research-002/tests/test_hctt256_exp3a_unit_scaling_and_auth.py Research-002/tests/test_hctt256_exp2_resume_final_hardening.py Research-002/tests/test_hctt256_exp2_resume_implementation.py Research-002/tests/test_hctt256_exp2_parent_init_qualification.py Research-002/tests/test_hctt256_objective_v2.py Research-002/tests/test_hctt256_scoped_training_auth.py -q
```
- **Result:** `56 passed, 13 warnings in 6.91s` (0 failures, 0 skipped).
- Verified sub-nanoscale unit invariance (`[2e-9, 4e-9, 1.0]` vs `alpha=0.001` -> `[2e-12, 4e-12, 0.001]`), `mm`->`m`, `mm/s`->`m/s`, `deg`->`rad`, `N*m`->`N*mm`, exact-zero static channels, all-static group rejection, missing/wrong-SHA/wrong-arch parent checkpoint rejection before consumption, and successful consumption ordering.

### Full `Research-002/tests` Local Run
- **Result:** `899 passed, 9 failed, 10 skipped, 13 warnings in 480.42s` (local Windows working tree).
- The 9 local failures are expected in this environment: 4 reflect the locally consumed Exp2 authorization file (`Research-002/experiments/hctt256_second_training/hctt256_experiment2_scoped_training_authorization.json`), and 5 are Linux OS vault isolation tests (`test_p51`, `test_p53`, `test_p55`, `test_p56`, `test_p57`) that require Linux `/proc` / OS-level isolation (verified in GitHub Actions Linux CI).

---

## 4. Governance Confirmation
- `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`.
- Zero production training, backpropagation, optimizer updates, production checkpoint modifications, authorization approvals/consumptions, or protected-split accesses were executed.
- Existing out-of-repo pending Exp 3A authorization was left untouched.
