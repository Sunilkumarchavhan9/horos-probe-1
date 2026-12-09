# HCTT-256 Experiment 2 — Resume Implementation Report

**Milestone:** `HCTT256_EXP2_RESUME_IMPLEMENTATION`  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Base `origin/main` Commit:** `a73d250` (PR #93 merged)  
**Branch:** `research/probe1-hctt256-exp2-resume-implementation`  
**PR Creation URL:** https://github.com/Sunilkumarchavhan9/horos-probe-1/pull/new/research/probe1-hctt256-exp2-resume-implementation

---

## 1. Resume Authorization Schema (`scoped_training_auth_v2.py`)

- Added versioned resume authorization schema (`_V2_RESUME_SPEC_FIELDS`) with `compute_v2_resume_spec_sha256()`, `compute_v2_resume_integrity_sha256()`, `generate_pending_resume_authorization_v2()`, and `verify_scoped_resume_authorization_v2()`.
- **Bound Fields:** `authorization_id` (must be distinct from `SCOPED_V2_AUTHORIZATION_ID` and `original_authorization_id`), `experiment_id`, `model_identifier`, `original_authorization_id`, `original_authorization_integrity_sha256`, `resume_checkpoint_sha256`, `source_best_checkpoint_sha256`, `candidate_config_sha256`, `resolved_runtime_config_sha256`, `resume_compatibility_sha256`, `objective_version`, `objective_v2_sha256`, `task_sampler_version`, `normalization_schema_version`, `train_split_sha256`, `val_split_sha256`, `start_epoch` (`10`), `max_epochs` (`40`), `remaining_epochs` (`30`), `global_step` (`6,580`), `batch_size` (`32`), `seed` (`3402026`), `resume_mode` (`true`), `output_dir`, `checkpoint_dir`, `permitted_entry_point`, `single_run_only` (`true`), `created_at_utc`, and `expires_at_utc`.
- **Cross-Mode Isolation:** `verify_scoped_training_authorization_v2()` rejects any artifact with `resume_mode=true` or `resume_checkpoint_sha256`, and `verify_scoped_resume_authorization_v2()` rejects any fresh artifact without `resume_mode=true`.
- **Generator Guard:** `generate_pending_resume_authorization_v2()` always emits `approval_status = "PENDING_HUMAN_APPROVAL"`, `approver_identity = null`, `consumed = false`, `consumed_at_utc = null`.

---

## 2. Configuration Compatibility Strategy (`trainer.py`)

- Added `RESUME_COMPAT_EXCLUDED_FIELDS = ("output_dir", "checkpoint_dir")` and `compute_resume_compatibility_sha256(train_config, arch_config)`.
- **Excluded Fields & Rationale:** Only `output_dir` and `checkpoint_dir` are excluded so resumed runs write into isolated directories (`runs/v2_1_resume_01`, `checkpoints/v2_1_resume_01`) without mutating `v2_1`. Every training-semantic field (`seed`, `epochs`, `batch_size`, `learning_rate`, `min_learning_rate`, `weight_decay`, `warmup_epochs`, `grad_clip_norm`, `early_stopping_patience`, `objective_version`, `objective_v2_config`, `task_sampling_strategy`, `normalization_config`, split SHA-256s, `parent_checkpoint_sha256`, and `arch_config`) remains strictly verified.
- **Separate Controls for Candidate vs. Checkpoint Compatibility:** `HCTTTrainingConfig.to_dict()` strips `candidate_config_sha256` before computing `config_sha256` and `resume_compatibility_sha256`, so source checkpoints do not independently store or verify `candidate_config_sha256`. Instead, `candidate_config_sha256` is verified separately against the candidate JSON and bound into the new resume authorization, while `resume_compatibility_sha256` verifies training-semantic compatibility against the checkpoint's stored `train_config` and `arch_config`.

---

## 3. Full-State Restoration (`trainer.py`)

- `load_checkpoint(..., allow_resume_output_override=True)` restores `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `start_epoch` (`10` -> continues at epoch `11..40`), `global_step` (`6,580`), `best_val_loss` (`5.153099`), `best_epoch` (`6`), and all 4 RNG states (`python`, `numpy`, `torch_cpu`, `torch_cuda`) before the next batch is sampled.
- `_evaluate_best_checkpoint_on_val()` snapshots and restores `(start_epoch, global_step, epochs_no_improve, history)` around `load_checkpoint(best_ckpt_path)` so final report metadata is preserved.

---

## 4. Legacy Early-Stopping Recovery Policy (`trainer.py`)

- **Proven Invariant:** `trainer.py` executes validation once per completed epoch (`epoch + 1`), resets `epochs_no_improve = 0` and updates `best_epoch = epoch + 1` on every `val_loss_avg < best_val_loss`, and increments `epochs_no_improve += 1` otherwise.
- **Migration:** When loading legacy checkpoints missing `epochs_no_improve`, `load_checkpoint()` validates `1 <= best_epoch <= start_epoch` (fail-closed otherwise) and derives `epochs_no_improve = start_epoch - best_epoch` (`10 - 6 = 4`).
- **New Checkpoints:** `save_checkpoint()` now persists `epochs_no_improve`, `history`, `source_authorization_id`, `run_id`, `resume_provenance`, and `resume_compatibility_sha256`. Missing epoch 1–10 loss history is explicitly marked `"UNAVAILABLE_PRIOR_TO_RESUME_EPOCH_1_TO_10"` rather than fabricated.

---

## 5. Output & Checkpoint Isolation (`trainer.py`)

- `_prepare_isolated_resume_directories()` verifies source `last.pt` and `best.pt` SHA-256s, fails closed if `checkpoint_dir` equals the source directory or if conflicting files/`training_report.json` exist, creates `runs/v2_1_resume_01` and `checkpoints/v2_1_resume_01`, idempotently copies `best.pt` and `last.pt` into the resume checkpoint directory, and verifies copied SHA-256s match the originals.

---

## 6. CLI Changes (`Research-002/scripts/train_hctt256.py`)

- Added `--resume-checkpoint`, `--source-best-checkpoint`, `--original-auth-artifact`, `--output-dir`, and `--checkpoint-dir` (output/checkpoint overrides rejected outside resume mode).
- Preserved `dataclasses.replace(cfg, ...)` so `--device auto` and resume directory overrides never drop `candidate_config_sha256`.

---

## 7. Files Changed

- `Research-002/src/world_model_vnext/scoped_training_auth_v2.py`
- `Research-002/src/world_model_vnext/trainer.py`
- `Research-002/scripts/train_hctt256.py`
- `Research-002/tests/test_hctt256_exp2_resume_implementation.py`
- `Research-002/experiments/hctt256_second_training/reports/hctt256_exp2_resume_implementation_report.md`

---

## 8. Synthetic Test Commands & Results & 9. Fresh-Training Compatibility

```powershell
$env:PYTHONPATH='C:\projects\horos-probe-1\Research-002\src;C:\projects\horos-probe-1\Research-002'
python -m pytest Research-002/tests/test_hctt256_exp2_resume_implementation.py Research-002/tests/test_hctt256_exp2_parent_init_qualification.py Research-002/tests/test_hctt256_objective_v2.py Research-002/tests/test_hctt256_scoped_training_auth.py -q
```

- **Result:** `25 passed in 3.97s` (0 failures, 0 skipped; zero production data loaded).
- Note: Local tests that assert the working-tree `hctt256_experiment2_scoped_training_authorization.json` is `PENDING_HUMAN_APPROVAL` (`test_hctt256_exp2_auth_guard_hardening.py`, `test_hctt256_exp2_final_auth_audit.py`, `test_hctt256_exp2_integration_hardening.py`) were not run locally against the consumed local file and will run in GitHub Actions CI against the checked-in pending file.

---

## 10. Authorization Lifecycle Verification

- Pre-deserialization SHA-256 check ensures `torch.load()` is never called on an unauthorized/mismatched `last.pt`.
- `mark_authorization_v2_consumed()` runs **after** resume authorization, original consumed-token check, config compatibility, dataset/stats prep, state restoration, and isolated directory copy verification, using mandatory `expected_spec_sha256` and `expected_integrity_sha256`.
- `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0` remain unchanged.

---

## 11. Original Checkpoint Preservation & 12. No-Production-Training Confirmation

- `Research-002/experiments/hctt256_second_training/checkpoints/v2_1/last.pt`: `720852a8ee0a1614b22d38a8fa8b7bdd5623dd3cd50a4ebe2f0a9a3a58eb3512` (untouched).
- `Research-002/experiments/hctt256_second_training/checkpoints/v2_1/best.pt`: `aa6c656d3c1728b9b0fcfe2d873ef7e10a25794f471614ddd03e30fb13c65537` (untouched).
- Original consumed authorization JSON remains unmodified and uncommitted.
- Zero production training, evaluation, or preflight was executed.
