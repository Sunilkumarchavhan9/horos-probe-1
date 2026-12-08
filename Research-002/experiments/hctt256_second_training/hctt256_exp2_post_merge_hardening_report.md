# HCTT-256 Experiment 2 — Post-Merge Authorization Hardening & Test Determinism Report

**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Base `origin/main` Commit:** `05aa96290d391db6a05c5f2b165bdcff7e1d22dd` (PR #92 merged)  
**Branch:** `research/probe1-hctt256-exp2-auth-final-test-determinism`  
**Suggested PR Title:** `HCTT-256 Exp2: Require consumption fingerprints and stabilize auth tests`  
**PR Creation URL:** https://github.com/Sunilkumarchavhan9/horos-probe-1/pull/new/research/probe1-hctt256-exp2-auth-final-test-determinism

---

## 1. Issues Addressed

1. **Mandatory consumption fingerprints (`scoped_training_auth_v2.py`, `trainer.py`):**
   - `mark_authorization_v2_consumed()` now requires `expected_spec_sha256: str` and `expected_integrity_sha256: str` as mandatory keyword-only parameters (no optional fallback).
   - Both fingerprints are validated via `_is_valid_sha256_hex()` (rejecting `None`, empty, malformed, non-hex, uppercase hex, or wrong-length digests) **before** acquiring the exclusive `*.consume.lock`.
   - Under the exclusive lock, the artifact is re-read from disk and both stored `spec_sha256` and `integrity_sha256` are unconditionally compared against the expected digests captured during initial verification.
   - `trainer.train()` passes `auth_meta["spec_sha256"]` and `auth_meta["integrity_sha256"]` directly from `assert_training_authorized()`.
2. **Time-independent test fixtures (`test_hctt256_exp2_auth_guard_hardening.py`, `test_hctt256_exp2_final_auth_audit.py`):**
   - Replaced hardcoded December 8, 2026 fixture timestamps with timestamps computed relative to `datetime.now(timezone.utc)` so successful verification/consumption and TOCTOU tests remain deterministic after December 15, 2026 without modifying the production authorization artifact.
   - Preserved explicit tests for not-yet-active (`before created_at_utc`) and expired (`>= expires_at_utc`) authorization states.
3. **Strengthened candidate fingerprint assertions (`test_hctt256_exp2_auth_guard_hardening.py`):**
   - Malformed `candidate_config_sha256` values (`None`, `""`, `"not-a-valid-sha"`, `"Z" * 64`, `"A" * 64`) assert `"requires a valid 64-hex candidate_config_sha256"`.
   - Syntactically valid but incorrect 64-hex digest (`"a" * 64`) asserts `"mismatch for 'candidate_config_sha256'"`.

---

## 2. Consumption Call-Site Audit (`mark_authorization_v2_consumed`)

| File | Call Site | Verification First? | Passes `expected_spec_sha256` & `expected_integrity_sha256`? |
|---|---|---|---|
| `Research-002/src/world_model_vnext/trainer.py` | `HCTTExperimentTrainer.train()` | Yes (`self.assert_training_authorized()`) | Yes (`auth_meta["spec_sha256"]`, `auth_meta["integrity_sha256"]`) |
| `Research-002/tests/test_hctt256_exp2_auth_guard_hardening.py` | Negative, TOCTOU, & concurrent tests | Yes (`trainer.assert_training_authorized()`) | Yes (plus explicit tests for omitted/malformed/mismatched rejection) |
| `Research-002/tests/test_hctt256_exp2_final_auth_audit.py` | `test_atomic_single_use_consumption_and_lock_protection` | Yes (`_verify_with_defaults()`) | Yes |

No other call sites exist in `Research-002/`.

---

## 3. Files Changed

- `Research-002/src/world_model_vnext/scoped_training_auth_v2.py`
- `Research-002/src/world_model_vnext/trainer.py`
- `Research-002/tests/test_hctt256_exp2_auth_guard_hardening.py`
- `Research-002/tests/test_hctt256_exp2_final_auth_audit.py`
- `Research-002/experiments/hctt256_second_training/hctt256_exp2_post_merge_hardening_report.md`

---

## 4. Synthetic Test Results (Zero Production Data)

```powershell
$env:PYTHONPATH='C:\projects\horos-probe-1\Research-002\src;C:\projects\horos-probe-1\Research-002'
python -m pytest Research-002/tests/test_hctt256_exp2_auth_guard_hardening.py Research-002/tests/test_hctt256_exp2_final_auth_audit.py Research-002/tests/test_hctt256_exp2_parent_init_qualification.py Research-002/tests/test_hctt256_exp2_integration_hardening.py Research-002/tests/test_hctt256_objective_v2.py Research-002/tests/test_hctt256_scoped_training_auth.py -q
```

- **Result:** `61 passed in 5.02s` (0 failures, 0 skipped).

---

## 5. CI Workflow Results (Base `main` Commit `05aa96290d391db6a05c5f2b165bdcff7e1d22dd`)

- `Research-002 pytest`: `completed` / `success`
- `Run HOROS PROBE-1 Regression Suite`: `completed` / `success`

---

## 6. Authorization State & Restriction Confirmation

- `Research-002/experiments/hctt256_second_training/hctt256_experiment2_scoped_training_authorization.json` was **not** modified (`approval_status = "PENDING_HUMAN_APPROVAL"`, `consumed = false`, `approver_identity = null`).
- `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0` remain unchanged.
- Zero production data was loaded, zero `trainer.train()` / production preflight runs executed, and all pinned Experiment 2 fingerprints remain unchanged.
