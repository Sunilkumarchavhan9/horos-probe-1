# HOROS PROBE-1 — HCTT-256 Experiment 2 Final Resume Readiness Audit

**Milestone:** `HCTT256_EXP2_FINAL_RESUME_READINESS_AUDIT`  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Audit Date:** 2026-12-09  
**Base `origin/main` Commit:** `fc9fd07e9be349ff9943764e241f543db46dbd6d` (PR #93, #94, #95 merged)  
**Fix Branch:** `research/probe1-hctt256-exp2-resume-readiness-fixes`

---

## 1. Repository and Commit State

- **`origin/main`:** `fc9fd07e9be349ff9943764e241f543db46dbd6d` (contains PR #93 `a73d250`, PR #94 `f1b0008`, and PR #95 `fc9fd07`).
- **Local `main`:** `efdc20c3fd0a5e8b9316d303d4d05f89c1aae24c` (historical local branch; left untouched).
- **Local Working Tree Preservation:**
  - Local consumed single-use authorization `Research-002/experiments/hctt256_second_training/hctt256_experiment2_scoped_training_authorization.json` (`M`) was preserved unmodified and uncommitted.
  - Local untracked Experiment 1 & Experiment 2 checkpoints (`checkpoints/v1/`, `checkpoints/v2_1/`) and local audit/preflight reports were preserved untouched.

---

## 2. Actual Local Checkpoint Hashes and Metadata

Inspected directly from disk using `hashlib.sha256` and `torch.load(..., map_location="cpu", weights_only=False)`:

| Field | `checkpoints/v2_1/last.pt` | `checkpoints/v2_1/best.pt` |
|---|---|---|
| **SHA-256** | `720852a8ee0a1614b22d38a8fa8b7bdd5623dd3cd50a4ebe2f0a9a3a58eb3512` | `aa6c656d3c1728b9b0fcfe2d873ef7e10a25794f471614ddd03e30fb13c65537` |
| **`epoch`** | `10` | `6` |
| **`global_step`** | `6580` | `3948` |
| **`val_loss`** | `5.361327047589459` | `5.1530985832214355` |
| **`best_val_loss`** | `5.1530985832214355` | `5.1530985832214355` |
| **`best_epoch`** | `6` | `6` |
| **`epochs_no_improve`** | Missing (legacy; derived as `10 - 6 = 4`) | Missing (legacy; derived as `6 - 6 = 0`) |
| **`config_sha256`** | `b6636370015e0b01d78efa21c74a619b4c250f11e15fc6b93293bff7e2f5f7d6` | `b6636370015e0b01d78efa21c74a619b4c250f11e15fc6b93293bff7e2f5f7d6` |
| **`objective_version`** | `v2` | `v2` |
| **`model_state_dict`** | Present (153 tensors) | Present (153 tensors) |
| **`optimizer_state_dict`** | Present (`state`, `param_groups`) | Present (`state`, `param_groups`) |
| **`scheduler_state_dict`** | Present (`_milestones`, `last_epoch`, `_last_lr`, `_schedulers`) | Present (`_milestones`, `last_epoch`, `_last_lr`, `_schedulers`) |
| **`rng_state`** | Present (`python`, `numpy`, `torch_cpu`, `torch_cuda`) | Present (`python`, `numpy`, `torch_cpu`, `torch_cuda`) |
| **`arch_config`** | Present (`HOROS-WM-vNext-alpha`, `d_model=256`, `num_layers=6`, `num_heads=8`) | Present (`HOROS-WM-vNext-alpha`, `d_model=256`, `num_layers=6`, `num_heads=8`) |
| **`train_config`** | Present (24 fields) | Present (24 fields) |
| **`history`** | Absent (`None`) | Absent (`None`) |

---

## 3. Resume Compatibility Verification

- **Config & Compatibility:** Both checkpoints carry `config_sha256 = b6636370015e0b01d78efa21c74a619b4c250f11e15fc6b93293bff7e2f5f7d6` and complete `train_config` + `arch_config`. `compute_resume_compatibility_sha256()` excludes only `output_dir` and `checkpoint_dir` while verifying all training-semantic hyperparameters, objective v2.1 config, sampler strategy, normalization config, split SHA-256s, parent checkpoint SHA-256, and `arch_config`.
- **Full-State Restoration:** `load_checkpoint(..., allow_resume_output_override=True)` restores `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `start_epoch=10` (resuming at epoch `11..40`), `global_step=6580`, `best_val_loss=5.1530985832214355`, `best_epoch=6`, derived `epochs_no_improve=4` (`< patience=8`), and all 4 RNG states (`python`, `numpy`, `torch_cpu`, `torch_cuda`).
- **Pre-Deserialization Gate:** Stage A verifies the resume authorization JSON, recomputes original consumed authorization `spec_sha256` and `integrity_sha256`, and verifies snapshot SHA-256s before any `torch.load(weights_only=False)`.

---

## 4. PR #95 Residual Review Audit

| Concern | Status | Source File & Function | Evidence / Fix Applied |
|---|---|---|---|
| **A. Final best-checkpoint evaluation safety** | **Confirmed Defect -> Fixed** | `Research-002/src/world_model_vnext/trainer.py`: `_validate_checkpoint_metadata()` / `_validate_source_best_checkpoint()` | Previously, `_validate_checkpoint_metadata()` did not validate `epochs_no_improve` or legacy `best_epoch` bounds (`1 <= best_epoch <= epoch`), so a `best.pt` missing `epochs_no_improve` with `best_epoch=None` could pass pre-consumption validation and fail after consumption in `_evaluate_best_checkpoint_on_val()`. Added explicit `epoch` / `epochs_no_improve` / `best_epoch` validation to `_validate_checkpoint_metadata()`. Verified by `test_best_checkpoint_invalid_early_stopping_rejected_before_consumption`. |
| **B. Atomic staging lock recovery** | **Confirmed Defect -> Fixed** | `Research-002/src/world_model_vnext/trainer.py`: `_atomic_stage_snapshot_no_overwrite()`, `_acquire_stage_lock()`, `_release_stage_lock()`, `_is_local_pid_alive()` | Previously, `.stage.lock` wrote an empty file with no owner metadata and had no stale-lock recovery. Implemented JSON owner metadata (`pid`, `host`, `token`, `created_at_utc`) and OS process-liveness check (`OpenProcess`/`GetExitCodeProcess` on Windows, `os.kill(pid, 0)` on POSIX). Dead local PID locks are recovered; active PID, foreign host, or unreadable locks fail closed without deletion. Verified by `test_atomic_stage_lock_recovers_dead_pid_and_refuses_active_pid`. |
| **C. History coverage accuracy** | **Confirmed Defect -> Fixed** | `Research-002/src/world_model_vnext/trainer.py`: `_summarize_restored_history()` | Previously, `historical_loss_records_status` used `len(self.history)`, allowing duplicate, invalid, or out-of-range epochs to inflate partial history counts. Added `_summarize_restored_history()` counting distinct valid integer epochs in `1..start_epoch`. Verified by `test_history_coverage_counts_distinct_valid_epochs_only`. |
| **D. Expiry test fixture** | **Already Fixed in `8466740` (Tightened Assertion)** | `Research-002/tests/test_hctt256_exp2_resume_final_hardening.py`: `test_stage_a_blocks_deserialization_on_pending_invalid_expired_consumed_mismatched` | Commit `8466740` already recomputed both `compute_v2_resume_spec_sha256` and `compute_v2_integrity_sha256` on `exp_art`. Added explicit `match="expired"` assertion for `exp_p` to prove the expiry guard is reached. |

---

## 5. Test Commands and Results

All tests below used **synthetic fixtures and temporary directories only** (zero production data loaded):

```powershell
$env:PYTHONPATH='C:\projects\horos-probe-1\Research-002;C:\projects\horos-probe-1\Research-002\src'
python -m pytest Research-002/tests/test_hctt256_exp2_resume_final_hardening.py Research-002/tests/test_hctt256_exp2_resume_implementation.py Research-002/tests/test_hctt256_exp2_parent_init_qualification.py Research-002/tests/test_hctt256_objective_v2.py Research-002/tests/test_hctt256_scoped_training_auth.py -q
```

- **Result:** `37 passed, 13 warnings in 5.96s` (0 failures, 0 skipped).
- **Note on Production Data:** No production training, preflight, calibration, or holdout evaluation was executed in this audit.

---

## 6. Experiment 2 vs. Stage 4 Research Plan Reconciliation

Reconciled against `stage36_stage4_readiness_assessment.md`, `stage37_research_audit.md`, `stage37_stage4_gate_matrix.md`, `stage37_statistical_analysis_plan.md`, `stage37_evaluation_runbook.md`, and `stage37_holdout_generation_spec.md`:

| Dimension | HCTT-256 Experiment 2 (`task-41641` / Resume) | Formal Stage 4 Research Plan |
|---|---|---|
| **Dataset Split** | Stage 3 production split: **700 train / 100 val** (plus 100 calib / 100 test untouched) | `stage35_final_split_manifest.json`: **698 train / 126 val / 126 calib** (120-ep Stage 3.5 holdout quarantined) |
| **Final Holdout** | Not part of Experiment 2 | Separate **240-episode** private replacement blind holdout (120 Prelift + 120 Peg-in-Hole across 8 strata) |
| **Objective** | `hctt256_objective_v2.1` (`v2`, teacher-free, train-only normalized NLL + bounded logvar prior + class-weighted focal + sysid) | **Locked 4-term objective** (`1.0*L_sim + 0.5*L_mode + 0.25*L_sysid + 0.10*L_distill`) is the authoritative baseline; experimental variants require explicit human sign-off |
| **Training Scope** | Max 40 epochs (resuming epochs `11..40` from `last.pt` epoch 10, `global_step=6580`) | Fresh Stage 4.1 student training on 698/126 under Gate 4.1 authorization (`TRAINING_PERMITTED = 1`, `EXECUTION_AUTHORIZED = 1`) |
| **Authorization Scope** | Separate single-use v2 resume authorization bound to `last.pt`, `best.pt`, and `700/100` split hashes | Separate Stage 4 Gate 4.1–4.10 progression |

### Explicit Scope Determination
- Experiment 2 **must be treated strictly as (1) an isolated continuation of the existing 700/100 Stage 3 experiment (`hctt256_stage3_exp2_objective_v2_1`)**.
- Experiment 2 is **NOT** the authoritative Stage 4 model-training experiment. Datasets, objectives, fingerprints, and authorization scopes must remain strictly separated.

---

## 7. Data-Access and Authorization Safety Verification

- Global governance flags remain `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0`.
- Original consumed authorization (`hctt256_experiment2_scoped_training_authorization.json`) was not modified, reset, or reused.
- No new resume authorization was generated or approved.
- No calibration, test, or final-holdout payloads were accessed; no replacement holdout or seeds were generated; no training or optimizer updates were executed.

---

## 8. Remaining Blockers

1. **Merge PR #96** (`research/probe1-hctt256-exp2-resume-readiness-fixes`) into `main` so the three residual fixes (`A`, `B`, `C`) and updated tests are on `main` and verified by GitHub Actions CI.
2. **Generate & Human-Approve a New Single-Use Resume Authorization Artifact** bound to `last.pt` (`720852a8...`), `best.pt` (`aa6c656d...`), the consumed original authorization, and isolated output/checkpoint directories (`runs/v2_1_resume_01`, `checkpoints/v2_1_resume_01`).

---

## 9. Final GO / NO-GO Decision

**Status:** `READY_FOR_SEPARATE_HUMAN_RESUME_AUTHORIZATION`

*(Contingent on merging the PR #96 readiness fixes and issuing a separately generated, human-approved single-use resume authorization artifact for the isolated 700/100 Experiment 2 continuation.)*

### Exact Next Action Required From Human Operator
1. Review and merge PR #96 (`research/probe1-hctt256-exp2-resume-readiness-fixes`) after GitHub Actions CI passes.
2. Generate a `PENDING_HUMAN_APPROVAL` resume authorization JSON via `generate_pending_resume_authorization_v2()` targeting `checkpoints/v2_1/last.pt`, `checkpoints/v2_1/best.pt`, `runs/v2_1_resume_01`, and `checkpoints/v2_1_resume_01`, and explicitly approve it (`approval_status = "APPROVED"`, non-empty `approver_identity`, recomputed `integrity_sha256`).
3. Only after approval, launch the isolated resume command:
   ```powershell
   $env:PYTHONPATH='C:\projects\horos-probe-1\Research-002\src;C:\projects\horos-probe-1\Research-002'
   python Research-002/scripts/train_hctt256.py `
     --config Research-002/experiments/hctt256_second_training/hctt256_experiment2_config_candidate.json `
     --resume Research-002/experiments/hctt256_second_training/checkpoints/v2_1/last.pt `
     --source-best-checkpoint Research-002/experiments/hctt256_second_training/checkpoints/v2_1/best.pt `
     --original-auth-artifact Research-002/experiments/hctt256_second_training/hctt256_experiment2_scoped_training_authorization.json `
     --auth-artifact <PATH_TO_APPROVED_RESUME_AUTH_JSON> `
     --output-dir Research-002/experiments/hctt256_second_training/runs/v2_1_resume_01 `
     --checkpoint-dir Research-002/experiments/hctt256_second_training/checkpoints/v2_1_resume_01 `
     --device auto
   ```
