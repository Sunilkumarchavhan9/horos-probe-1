# HOROS PROBE-1 — HCTT-256 Experiment 2 Resume Authorization Generation Report

**Status:** `PENDING_HUMAN_APPROVAL`  
**Generated At (UTC):** `2026-12-09T11:02:17.113109Z`  
**Expires At (UTC):** `2026-12-16T11:02:17.113109Z`  
**Verified `origin/main` Commit:** `075cc6894c7e65537bc304ec9a533ef03df0be88` (PR #96 merged)

---

## 1. Verified Source Artifacts & Checkpoints

- **Original `last.pt`:** `Research-002/experiments/hctt256_second_training/checkpoints/v2_1/last.pt`
  - **SHA-256:** `720852a8ee0a1614b22d38a8fa8b7bdd5623dd3cd50a4ebe2f0a9a3a58eb3512`
  - **Metadata:** `epoch = 10`, `global_step = 6580`
- **Original `best.pt`:** `Research-002/experiments/hctt256_second_training/checkpoints/v2_1/best.pt`
  - **SHA-256:** `aa6c656d3c1728b9b0fcfe2d873ef7e10a25794f471614ddd03e30fb13c65537`
- **Original Consumed Authorization:** `Research-002/experiments/hctt256_second_training/hctt256_experiment2_scoped_training_authorization.json`
  - **`authorization_id`:** `AUTH-HCTT256-STAGE3-EXP2-OBJECTIVE-V2-1`
  - **`approval_status`:** `APPROVED` (`approver_identity = "SUNIL KUMAR CHAVHAN"`)
  - **`consumed`:** `true` (`consumed_at_utc = "2026-12-08T18:15:30.587978Z"`)
  - **`expires_at_utc`:** `2026-12-15T09:00:00Z`
  - **`spec_sha256`:** `aeb519d3e9a0f92844135e85ca086eb58ef2e4c27ded5fce465f0b55065d45e7` (recomputed & matched)
  - **`integrity_sha256`:** `34bd99a954601aecd552fa5f2a85ab841db27837594c2e7b3f316593d8a538df` (recomputed & matched)
  - **File SHA-256:** `dda32e3c5ebfcc1b0454ae5f055c39319c6afde4c01295b1a1d631f837fc6524`

---

## 2. New Pending Resume Authorization Summary

- **New Authorization ID:** `AUTH-HCTT256-STAGE3-EXP2-RESUME-01`
- **Pending Artifact Path (outside Git repo):** `C:\Users\sunil kumar\.horos\authorizations\hctt256_exp2_resume_01.pending.json`
- **Experiment ID:** `hctt256_stage3_exp2_objective_v2_1`
- **Model Identifier:** `HOROS-WM-vNext-alpha`
- **Schedule & State:** `start_epoch = 10`, `max_epochs = 40`, `remaining_epochs = 30`, `global_step = 6580`, `batch_size = 32`, `seed = 3402026`, `resume_mode = true`, `single_run_only = true`
- **Approval State:** `approval_status = "PENDING_HUMAN_APPROVAL"`, `approver_identity = null`, `consumed = false`, `consumed_at_utc = null`

---

## 3. Bound Fingerprints & Directory Isolation

| Field | Value |
|---|---|
| `original_authorization_id` | `AUTH-HCTT256-STAGE3-EXP2-OBJECTIVE-V2-1` |
| `original_authorization_integrity_sha256` | `34bd99a954601aecd552fa5f2a85ab841db27837594c2e7b3f316593d8a538df` |
| `resume_checkpoint_sha256` | `720852a8ee0a1614b22d38a8fa8b7bdd5623dd3cd50a4ebe2f0a9a3a58eb3512` |
| `source_best_checkpoint_sha256` | `aa6c656d3c1728b9b0fcfe2d873ef7e10a25794f471614ddd03e30fb13c65537` |
| `candidate_config_sha256` | `27aa3c73d28d46b72633669f11ac0f8b50352f15a6c36edc54ec86d702b9afd4` |
| `resolved_runtime_config_sha256` | `b6636370015e0b01d78efa21c74a619b4c250f11e15fc6b93293bff7e2f5f7d6` |
| `resume_compatibility_sha256` | `5178bcb19b4d3938c63686e0dd0095ed89dcdb0558eedef1a39fc716efc99f3f` |
| `objective_version` | `hctt256_objective_v2.1` |
| `objective_v2_sha256` | `ecde6ba912e83e5aae6fa4a49a50c4e4d0928994edb226c4e467c7ec1e8a5b95` |
| `task_sampler_version` | `hctt256_task_balanced_sampler_v1.0` |
| `normalization_schema_version` | `hctt256_train_only_norm_v1.1` |
| `train_split_sha256` | `9c834469db58b35a00e7ecfbe1de47f01c2fb8208d3df4619ae110e735eb0a05` |
| `val_split_sha256` | `abb61490948828b06120e23debe1eee6631770d349b597e9a0333360b6bc705e` |
| `output_dir` | `Research-002/experiments/hctt256_second_training/runs/v2_1_resume_01` |
| `checkpoint_dir` | `Research-002/experiments/hctt256_second_training/checkpoints/v2_1_resume_01` |
| `permitted_entry_point` | `Research-002/scripts/train_hctt256.py` |
| `spec_sha256` | `cbab1fe342836a93c660e60156dc31700d42db5d6eecbc8afa5cf783d82f081c` (verified) |
| `integrity_sha256` | `4b78cd933a58fb5d6e01c8609e1680da55fe15cdf94fa7e81d529383cab18bea` (verified) |

---

## 4. Preservation & Governance Confirmation

- Original `checkpoints/v2_1/last.pt`, `checkpoints/v2_1/best.pt`, and `hctt256_experiment2_scoped_training_authorization.json` remain byte-for-byte unchanged.
- Global governance flags remain `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0`.
- The new authorization remains strictly `PENDING_HUMAN_APPROVAL` and unconsumed; no training, backward pass, or evaluation was executed.
