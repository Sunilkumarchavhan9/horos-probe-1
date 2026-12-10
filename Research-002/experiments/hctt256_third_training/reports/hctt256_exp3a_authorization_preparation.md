# HOROS PROBE-1 — HCTT-256 Experiment 3A Scoped Training Authorization Preparation

**Final Disposition:** `BLOCKED_AUTHORIZATION_SCHEMA`  
**Prepared At (UTC):** `2026-12-10`  
**Verified `origin/main` Commit:** `5170de8` (PR #99 merged)  
**Target Experiment:** `hctt256_stage3_exp3a_unit_invariant_state_scaling_v2`

---

## 1. Pending Authorization Artifact Summary

- **Authorization ID:** `AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-01`
- **Artifact Path (outside Git repo):** `C:\Users\sunil kumar\.horos\authorizations\hctt256_exp3a_unit_scaling_01.pending.json`
- **Approval State:** `PENDING_HUMAN_APPROVAL` (`approver_identity = null`, `consumed = false`, `consumed_at_utc = null`, `single_run_only = true`)
- **`spec_sha256`:** `3de0d90e7ce0f37668eaa46da6a0c375862d82b7f63cdd7bbbb6c8b8a8ce4583`
- **`integrity_sha256`:** `8dceadf2337ad5e17465862b79205a67fdcab792d9c3247ae1cef68126d7e50b`

---

## 2. Verified Source Hashes & Preflight Checks

- **Frozen Config Path:** `Research-002/experiments/hctt256_third_training/design/hctt256_exp3a_training_config_frozen.json`
  - **Raw Configuration File SHA-256:** `c3ed29a1e5224c7bdf4d4955fd57d42e26afa72d38fc8f6e4f2dab6ef193babd`
  - **Canonical `candidate_config_sha256` (excluding `candidate_config_sha256`, sorted keys, compact `("," , ":")`):** `ba6bac61db088b8c2eef5896b032259a22beeb4f2555bd495f07a61b19eac85a`
  - **Resolved Runtime Configuration SHA-256:** `6ae3d63a9f44b6a7a4d6e911573de5e1f7854d6219729f6cc721ace692119edd`
  - **Objective SHA-256:** `9e51f86b800c23bb30667c30a0037422076aa51c734b22056157b1557bc6641b`
  - *(Note: The earlier draft pending artifact `hctt256_exp3a_unit_scaling_01.pending.json` bound `raw_file_sha256` instead of `canonical_candidate_config_sha256` and is superseded; a new pending authorization will be generated only after the runtime implementation PR is merged.)*
- **Parent Checkpoint:** `Research-002/experiments/hctt256_first_training/checkpoints/v1/best.pt`
  - **SHA-256:** `66abf7558a2f48039696393ba58aa302bcde1f35fa1dcdce016f723d71c91221` (verified match)
- **Stage 3 Splits:**
  - **Train Split SHA-256:** `9c834469db58b35a00e7ecfbe1de47f01c2fb8208d3df4619ae110e735eb0a05` (verified match)
  - **Validation Split SHA-256:** `abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e` (verified match)
- **Isolated Output Directories:**
  - `output_dir`: `Research-002/experiments/hctt256_third_training/runs/exp3a_v2`
  - `checkpoint_dir`: `Research-002/experiments/hctt256_third_training/checkpoints/exp3a_v2`
- **Governance Flags:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`.

---

## 3. Approved Scope & Prohibited Operations

- **Scope (when unblocked and human-approved):** One fresh 40-epoch run (`batch_size = 32`, `lr = 0.0003 -> 0.00001`, `seed = 3402026`, `oversample_smaller`) initialized from `v1/best.pt` on Stage 3 `train` (`700` episodes) with read-only evaluation on Stage 3 `val` (`100` episodes), writing exclusively to `runs/exp3a_v2` and `checkpoints/exp3a_v2`.
- **Prohibited:** Modifying `v1` or `v2.1` checkpoints, continuing from `v2.1`, reusing consumed Experiment 2 authorizations, altering frozen Experiment 3A config/class/objective weights, accessing `calib`/`test`/`holdout` splits, generating holdouts, running simulators/robots, or modifying global governance flags.

---

## 4. Blocking Schema & Implementation Findings (`BLOCKED_AUTHORIZATION_SCHEMA`)

Inspection of `Research-002/src/world_model_vnext/scoped_training_auth_v2.py` and `trainer.py` identified two concrete blockers that prevent `AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-01` from passing runtime verification as-is:
1. **Hardcoded Experiment 2 Constants in Verifier (`scoped_training_auth_v2.py:232`, `trainer.py`):** `verify_scoped_training_authorization_v2()` hardcodes `authorization_id == "AUTH-HCTT256-STAGE3-EXP2-OBJECTIVE-V2-1"` (`SCOPED_V2_AUTHORIZATION_ID`), and `trainer.py` passes `SCOPED_V2_NORM_SCHEMA_VERSION = "hctt256_train_only_norm_v1.1"`. It will reject `AUTH-HCTT256-STAGE3-EXP3A-UNIT-SCALING-01` and `hctt256_train_only_norm_v1.3_unit_invariant_state`.
2. **Unimplemented Scaling Policy (`losses_v2.py`, `trainer.py`):** `compute_train_only_task_stats()` and `prepare_v2_statistics()` do not yet parse or apply `normalization.state_channel_scaling_policy` (`bounded_relative_group_std`).

**Required Next Step Before Human Approval:** Merge a focused PR updating `scoped_training_auth_v2.py`, `losses_v2.py`, and `trainer.py` to (a) support Experiment 3A's `authorization_id` and `normalization_schema_version` without weakening Experiment 2's checks, and (b) implement `bounded_relative_group_std` with synthetic unit tests. Then regenerate/approve the pending authorization and run read-only preflight before training.
