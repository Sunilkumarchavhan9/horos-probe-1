# HCTT-256 Experiment 2 — Resume Recovery Security & Correctness Hardening Report

**Milestone:** `HCTT256_EXP2_RESUME_FINAL_HARDENING`  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Base `origin/main` Commit:** `f1b000805020b89ca78dbe09ee5db2d400df1f89` (PR #94 merged)  
**Branch:** `research/probe1-hctt256-exp2-resume-final-hardening`  
**PR Creation URL:** https://github.com/Sunilkumarchavhan9/horos-probe-1/pull/new/research/probe1-hctt256-exp2-resume-final-hardening

---

## 1. All 11 Findings Resolved

1. **Two-Stage Pre-Deserialization Authorization (`trainer.py`, `scoped_training_auth_v2.py`):**
   - **Stage A** runs `verify_scoped_resume_authorization_v2()` and verifies exact snapshot byte SHA-256s **before** any `torch.load(weights_only=False)` call. Pending, invalid, expired, consumed, or mismatched authorizations never reach deserialization.
   - **Stage B** runs after deserializing the approved `last.pt` snapshot and verifies `epoch`, `global_step`, `config_sha256`, `optimizer_state_dict`, `scheduler_state_dict`, `rng_state`, `remaining_epochs`, and early-stopping state.
2. **Recomputed Original Authorization Integrity (`scoped_training_auth_v2.py`):**
   - `verify_scoped_resume_authorization_v2()` reads the original authorization JSON, verifies `authorization_id`, `approval_status == APPROVED`, `consumed == True`, recomputes `compute_v2_spec_sha256(orig_art)` and `compute_v2_integrity_sha256(orig_art)`, and compares the recomputed integrity digest against `original_authorization_integrity_sha256`.
3. **Stable Checkpoint Snapshots (`trainer.py`):**
   - `_capture_checkpoint_snapshot()` copies source `last.pt` and `best.pt` bytes to private temporary files, flushes/fsyncs, computes SHA-256 from the exact snapshot bytes, deserializes from the snapshot, stages from the snapshot bytes, verifies staged hashes, and cleans up snapshot temp files in `TemporaryDirectory` on all paths.
4. **Non-Mutating Source `best.pt` Validation (`trainer.py`):**
   - `_validate_source_best_checkpoint()` validates `best.pt` SHA-256, `arch_config`, `model_state_dict` keys/shapes, `config_sha256`/`resume_compatibility_sha256`, objective/sampler/norm/class-weight/split fingerprints, and required evaluation metadata **before** consuming the new resume authorization and without mutating active `last.pt` training state.
5. **Source/Destination Alias Rejection (`trainer.py`):**
   - `_assert_disjoint_resume_paths()` uses `Path.resolve()`, `is_relative_to()` nesting checks, and `os.path.samefile()` (catching symlinks and hard links on files and parent directories).
6. **Atomic No-Overwrite Staging (`trainer.py`):**
   - `_atomic_stage_snapshot_no_overwrite()` writes to a unique temp file in `ckpt_dir`, flushes/fsyncs, verifies SHA-256, publishes atomically without overwriting (`os.link` or exclusive lock + `os.replace`), accepts pre-existing files only on exact SHA-256 match, and cleans up temp files on failure.
7. **Pre-Consumption Early Stopping Enforcement (`trainer.py`):**
   - `train()` checks `self.epochs_no_improve >= self.train_config.early_stopping_patience` **before** consuming the resume authorization or running any optimizer step (patience `8` with counter `8` stops before consumption; counter `7` allows one epoch).
8. **Unified Resume Authorization ID Validation (`scoped_training_auth_v2.py`):**
   - Shared `_validate_distinct_resume_authorization_id()` in both `generate_pending_resume_authorization_v2()` and `verify_scoped_resume_authorization_v2()` rejects missing, empty, whitespace-only, padded, or duplicate IDs.
9. **Mandatory `--original-auth-artifact` in Experiment 2 Resume CLI (`train_hctt256.py`):**
   - Marked required in Experiment 2 (`v2`) resume mode and validated (non-None, existing, readable) before opening any checkpoint, while remaining optional in unrelated modes.
10. **Candidate vs. Checkpoint Compatibility Clarification (`hctt256_exp2_resume_implementation_report.md`):**
    - Documented `candidate_config_sha256` (bound into resume authorization) and `resume_compatibility_sha256` (checkpoint training-semantic compatibility) as separate controls.
11. **Accurate Historical Loss Coverage (`trainer.py`):**
    - `historical_loss_records_status` is derived dynamically from `len(self.history)` before resumed epochs (`AVAILABLE_EPOCHS_1_TO_10`, `UNAVAILABLE_PRIOR_TO_RESUME_EPOCH_1_TO_10`, or `PARTIAL_HISTORY_...`).

---

## 2. Synthetic Verification Results (Zero Production Data)

```powershell
$env:PYTHONPATH='C:\projects\horos-probe-1\Research-002\src;C:\projects\horos-probe-1\Research-002;C:\projects\horos-probe-1\Research-002\tests'
python -m pytest Research-002/tests/test_hctt256_exp2_resume_final_hardening.py Research-002/tests/test_hctt256_exp2_resume_implementation.py Research-002/tests/test_hctt256_exp2_parent_init_qualification.py Research-002/tests/test_hctt256_objective_v2.py Research-002/tests/test_hctt256_scoped_training_auth.py -q
```

- **Result:** `34 passed in 5.93s` (0 failures, 0 skipped; synthetic fixtures and temporary directories only).

---

## 3. Preservation & No-Execution Confirmations

- Original `checkpoints/v2_1/last.pt` (`720852a8ee0a1614b22d38a8fa8b7bdd5623dd3cd50a4ebe2f0a9a3a58eb3512`) and `checkpoints/v2_1/best.pt` (`aa6c656d3c1728b9b0fcfe2d873ef7e10a25794f471614ddd03e30fb13c65537`) remain untouched.
- Original consumed authorization JSON remains unmodified and uncommitted; `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0`.
- Zero production training, preflight, or validation evaluation occurred.
