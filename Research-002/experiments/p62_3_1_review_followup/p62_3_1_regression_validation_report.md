# HOROS PROBE-1 — P62.3.1 Regression Validation Report

## 1. Environment & Dependency Versions

- **OS / Runtime:** WSL2 Ubuntu 22.04
- **Python:** `3.10.12`
- **Dependencies:** `numpy==2.2.6`, `torch==2.14.1+cpu`, `scipy==1.15.3`, `pytest==9.2.0`, `cryptography==3.4.8`

## 2. Focused & Regression Test Results

| Suite | Command | Result | Duration |
|---|---|---|---|
| **P62.1 + P62.2 + P62.3 + P62.3.1** | `PYTHONPATH=Research-002:Research-002/src python3 -m pytest Research-002/tests/test_p62_variable_contact_world_model.py Research-002/tests/test_p62_2_hcttn_integrity.py Research-002/tests/test_p62_3_physical_identifiability.py Research-002/tests/test_p62_3_1_review_followup.py -v` | **44 passed** | 2.82s |
| **Pre-P62.3 Baseline (`73412e7`)** | `PYTHONPATH=Research-002:Research-002/src python3 -m pytest Research-002/tests -q` | **656 passed, 6 failed** | 190.74s |
| **P62.3.1 Branch (`fix/probe1-p623-review-followup`)** | `PYTHONPATH=Research-002:Research-002/src python3 -m pytest Research-002/tests -q` | **674 passed, 6 failed** | 172.94s |

## 3. Baseline Failure Comparison

Both the pre-P62.3 baseline (`73412e7d49669933d75c88538af6cc56c0b7c25c`) and the P62.3.1 branch produced the same 6 failures under the identical WSL2 / Python 3.10.12 environment, showing that these compared test runs found no additional failing tests (without establishing zero regressions in untested behavior):

1. `test_p39_stage3_pilot.py::test_saved_episode_modes_belong_to_contact_mode_enum` — `TypeError` in Python 3.10 `Enum.__contains__` (`int in ContactMode`; supported in Python 3.12+ CI).
2. `test_p55_stage37c3_adversarial_validation.py::test_01_worker_identity_and_privilege_escalation_denial` — WSL2 unprivileged capability/namespace environment (`escalation_prevented is False`).
3. `test_p55_stage37c3_adversarial_validation.py::test_03_vault_invisibility_via_symlink_and_procfs` — WSL2 `/proc/1/root` visibility (`proc_1_root_accessible is True`).
4. `test_p56_stage37c4_cross_runtime_acceptance.py::test_11_comprehensive_vault_isolation_multi_route` — WSL2 `/proc/1/root` route (`any_route_accessible is True`).
5. `test_p57_stage37c5_attestation_trust_closure.py::test_02_signature_tampering_and_public_key_substitution` — `cryptography==3.4.8` lacks `_Ed25519PublicKey.public_bytes_raw()` (available in newer `cryptography` in CI).
6. `test_p57_stage37c5_attestation_trust_closure.py::test_11_actual_protected_target_access_through_procfs` — WSL2 `/proc/1/root` route (`status == 'ACCESSIBLE'`).

All 18 added tests (`+11` in P62.3 + `+7` in P62.3.1) and all 44 P62.x tests pass with 0 failures and 0 warnings.
