# P62.3.2 Regression Validation Report

## 1. Focused P62 Test Suite

- **Command:** `PYTHONPATH=Research-002:Research-002/src python3 -m pytest Research-002/tests/test_p62_variable_contact_world_model.py Research-002/tests/test_p62_2_hcttn_integrity.py Research-002/tests/test_p62_3_physical_identifiability.py Research-002/tests/test_p62_3_1_review_followup.py Research-002/tests/test_p62_3_2_final_integrity.py -v`
- **Environment:** WSL2 Ubuntu-22.04 (`Python 3.10.12`, `pytest 9.2.0`, `numpy 2.2.6`, `torch 2.14.1+cpu`, `scipy 1.15.3`)
- **Result:** `59 passed in 2.97s` (0 failed, 0 skipped)
  - `test_p62_variable_contact_world_model.py`: 14 passed
  - `test_p62_2_hcttn_integrity.py`: 12 passed
  - `test_p62_3_physical_identifiability.py`: 11 passed
  - `test_p62_3_1_review_followup.py`: 7 passed
  - `test_p62_3_2_final_integrity.py`: 15 passed (8 compliance legacy-field consistency tests + 7 `ContactToken.from_dict` frame-parity tests)

## 2. Full `Research-002/tests` Regression Run (Local WSL2)

- **Command:** `PYTHONPATH=Research-002:Research-002/src python3 -m pytest Research-002/tests -q` (executed on a clean `/tmp/horos-p6232-run` ext4 copy in WSL2, deleted immediately afterward)
- **Environment:** WSL2 Ubuntu-22.04 (`Python 3.10.12`, `cryptography 3.4.8`)
- **Result:** `689 passed, 6 failed, 1 warning in 172.34s (0:02:52)`
- **Pre-Existing Local WSL2 / Python 3.10.12 Environment Failures (Unrelated to P62.3.2):**
  1. `Research-002/tests/test_p39_stage3_pilot.py::test_saved_episode_modes_belong_to_contact_mode_enum` — Python 3.10 `Enum.__contains__` raises `TypeError` for `int in ContactMode` (supported in Python 3.12+).
  2. `Research-002/tests/test_p55_stage37c3_adversarial_validation.py::test_01_worker_identity_and_privilege_escalation_denial` — WSL2 privilege/namespace environment behavior.
  3. `Research-002/tests/test_p55_stage37c3_adversarial_validation.py::test_03_vault_invisibility_via_symlink_and_procfs` — WSL2 `/proc/1/root` namespace behavior.
  4. `Research-002/tests/test_p56_stage37c4_cross_runtime_acceptance.py::test_11_comprehensive_vault_isolation_multi_route` — WSL2 `/proc/1/root` namespace behavior.
  5. `Research-002/tests/test_p57_stage37c5_attestation_trust_closure.py::test_02_signature_tampering_and_public_key_substitution` — `cryptography 3.4.8` lacks `_Ed25519PublicKey.public_bytes_raw()`.
  6. `Research-002/tests/test_p57_stage37c5_attestation_trust_closure.py::test_11_actual_protected_target_access_through_procfs` — WSL2 `/proc/1/root` namespace behavior.

## Scope Statement

The focused P62 test runs observed all 59 tests passing, and the full local WSL2 run observed 689 passing tests with only the 6 pre-existing WSL2/Python 3.10.12 environment failures listed above. This establishes that the executed tests found no regressions in the covered test suite; it does not claim zero regressions in untested behavior. GitHub Actions CI checks will run on the PR commit in the hosted Linux environment.
