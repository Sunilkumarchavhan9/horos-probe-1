# HCTT-256 Experiment 2 — Authorization Guard Final Hardening Report

**Milestone:** `HCTT256_EXP2_AUTHORIZATION_GUARD_FINAL_HARDENING`  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Base `origin/main` Commit:** `45d2d36` (includes PR #91)  
**Hardening Branch:** `research/probe1-hctt256-exp2-auth-guard-hardening`  
**PR Creation URL:** https://github.com/Sunilkumarchavhan9/horos-probe-1/pull/new/research/probe1-hctt256-exp2-auth-guard-hardening

---

## 1. Identified Global Governance Bypass & Fix

- **Bypass Identified:** In `HCTTExperimentTrainer.assert_training_authorized()` (`Research-002/src/world_model_vnext/trainer.py`), `if TRAINING_PERMITTED == 1 and EXECUTION_AUTHORIZED == 1: return None` executed **before** the `objective_version == "v2"` branch, allowing global flags `(1, 1)` to bypass `verify_scoped_training_authorization_v2()`. Additionally, `verify_scoped_training_authorization_v2()` checked `EXECUTION_AUTHORIZED != 0` but not `TRAINING_PERMITTED != 0`.
- **Fix Applied:**
  - `objective_version == "v2"` is now checked **first** in `assert_training_authorized()` and never returns early on global flags.
  - Both `assert_training_authorized()` (for `v2`) and `verify_scoped_training_authorization_v2()` reject execution whenever `TRAINING_PERMITTED != 0 or EXECUTION_AUTHORIZED != 0`.
  - Experiment 1 (`v1`) preserves its existing global-flag behavior.

### Global Flag Behavior Matrix (`v2`)

| `TRAINING_PERMITTED` | `EXECUTION_AUTHORIZED` | Experiment 2 (`v2`) Behavior | Experiment 1 (`v1`) Behavior |
|---:|---:|---|---|
| `0` | `0` | Eligible for scoped v2 authorization (requires valid `APPROVED` unconsumed artifact) | Requires scoped v1 authorization |
| `0` | `1` | **Rejected** (`TrainingAuthorizationError`) | Requires scoped v1 authorization |
| `1` | `0` | **Rejected** (`TrainingAuthorizationError`) | Requires scoped v1 authorization |
| `1` | `1` | **Rejected** (`TrainingAuthorizationError` — no bypass) | Global bypass (`returns None`) |

---

## 2. Mandatory Candidate Configuration Fingerprint Enforcement

- `verify_scoped_training_authorization_v2()` now validates `_is_valid_sha256_hex(candidate_config_sha256)` unconditionally and rejects `None`, empty, malformed, or mismatched `candidate_config_sha256` values.
- `trainer.assert_training_authorized()` always passes `self.train_config.candidate_config_sha256` to `verify_scoped_training_authorization_v2()`, alongside `resolved_runtime_config_sha256`, `objective_version`, `objective_v2_sha256`, `task_sampler_version`, and `normalization_schema_version`.
- All pinned Experiment 2 fingerprints remain unchanged.

---

## 3. Atomic Consumption Lifecycle & TOCTOU Hardening

`mark_authorization_v2_consumed()` (`Research-002/src/world_model_vnext/scoped_training_auth_v2.py`) now enforces:

1. Pre-consumption verification captures `expected_spec_sha256` and `expected_integrity_sha256` from `assert_training_authorized()`.
2. `trainer.train()` performs dataset verification, train-only normalization, and parent-checkpoint initialization **before** calling `mark_authorization_v2_consumed()`.
3. Exclusive lock acquisition via `os.open(..., os.O_CREAT | os.O_EXCL | os.O_WRONLY)` on `*.consume.lock`.
4. Under the lock, re-reads the authorization JSON from disk and re-validates `spec_sha256`, `integrity_sha256`, `expected_spec_sha256`, `expected_integrity_sha256`, `approval_status == "APPROVED"`, non-empty `approver_identity`, `consumed == False`, `single_run_only == True`, and `created_at_utc <= now < expires_at_utc`.
5. Marks `consumed = True`, sets `consumed_at_utc`, recomputes `integrity_sha256`, and atomically replaces via `os.replace(tmp_path, path)`.
6. Cleans up temporary and lock files created by this invocation in `finally`.

- **Stale Lock Policy:** A pre-existing `*.consume.lock` file is **never** automatically deleted because it may belong to an active competing consumer; stale locks after process crashes require manual operator inspection and cleanup.

---

## 4. TOCTOU & Concurrency Test Results

Synthetic tests in `Research-002/tests/test_hctt256_exp2_auth_guard_hardening.py` verified:
- Artifact `spec_sha256` tampering between verification and consumption -> rejected (`TOCTOU violation`).
- Approval status reversion to `PENDING_HUMAN_APPROVAL` between verification and consumption -> rejected (`not approved`).
- Expiration during the consumption window -> rejected (`expired`).
- Simultaneous two-thread consumption race (`threading.Barrier(2)`) -> `["CONSUMED", "REJECTED"]` with zero leftover `*.tmp` or `*.consume.lock` files; subsequent consumption rejected (`already been consumed`).

---

## 5. Approval Identity Limitations

- `spec_sha256` and `integrity_sha256` are **SHA-256 tamper-detection digests**, **not** cryptographic digital signatures.
- `approver_identity` is an **unauthenticated operator text field**; its presence does **not** cryptographically prove a real GitHub or OS user identity. Explicit human approval in the artifact is required, while identity provenance relies on repository/PR review controls.

---

## 6. Exact Synthetic Test Commands & Results

```powershell
$env:PYTHONPATH='C:\projects\horos-probe-1\Research-002\src;C:\projects\horos-probe-1\Research-002'
python -m pytest Research-002/tests/test_hctt256_exp2_auth_guard_hardening.py Research-002/tests/test_hctt256_exp2_final_auth_audit.py Research-002/tests/test_hctt256_exp2_parent_init_qualification.py Research-002/tests/test_hctt256_exp2_integration_hardening.py Research-002/tests/test_hctt256_objective_v2.py Research-002/tests/test_hctt256_scoped_training_auth.py -q
```

- **Result:** `59 passed in 4.88s` (0 failures, 0 skipped).

---

## 7. Files Changed

- `Research-002/src/world_model_vnext/scoped_training_auth_v2.py`
- `Research-002/src/world_model_vnext/trainer.py`
- `Research-002/tests/test_hctt256_exp2_auth_guard_hardening.py`
- `Research-002/tests/test_hctt256_exp2_final_auth_audit.py`
- `Research-002/tests/test_hctt256_exp2_integration_hardening.py`
- `Research-002/experiments/hctt256_second_training/hctt256_exp2_auth_guard_hardening_report.md`

---

## 8. Confirmations

- **Zero production data access:** Only synthetic fixtures, temporary files, and mocked datasets were used.
- **Zero training / preflight execution:** `trainer.train()` was never executed against production data, no optimizer updates ran, and no production preflight ran.
- **Pending authorization preserved:** `Research-002/experiments/hctt256_second_training/hctt256_experiment2_scoped_training_authorization.json` remains `approval_status = "PENDING_HUMAN_APPROVAL"`, `consumed = false`, `approver_identity = null`; `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0`.
