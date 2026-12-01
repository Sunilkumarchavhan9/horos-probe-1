# HOROS PROBE-1 — P63.1 HCTT-N Native Evaluation Engine Report

**Branch:** `research/probe1-p631-hcttn-evaluator`  
**Governance State:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

## 1. Delivered Software

- **`Research-002/src/world_model_vnext/hctt_n_evaluator.py` (`HCTTNReadOnlyEvaluator`):**
  - Evaluates all 12 `HCTTNWorldModel` output heads (`delta_state`, `net_wrench`, `contact_forces`, `contact_mode_probs`, `time_to_slip`, `contact_loss_prob`, `dynamic_mass`, `friction_estimates`, `compliance_estimates`, `stability_margin`, `recovery_feasibility`, `trust_score`) across `N in {3, 4, 5}`, mixed-contact batches, dynamic contact masks, and future horizons `H in {1, 3, 5, 10, 20}` at 100 Hz.
  - Explicitly reports `inertia` as `UNSUPPORTED` (HCTT-N has no independent inertia prediction head).
  - Returns `NOT_AVAILABLE` for missing targets and `UNIDENTIFIABLE` when required qualification/identifiability masks are absent or empty (e.g., `dynamic_mass` without `dynamic_mass_qualified_mask`).
  - Enforces target separation, privileged-input rejection (`assert_no_privileged_keys_in_inputs`, `assert_no_privileged_contact_data`), finite-prediction validation, `model.eval()` + `torch.inference_mode()`, zero parameter mutation, and redacted aggregate output (`verify_redacted_benchmark_output`).
  - Preserves `HCTTReadOnlyEvaluator` (`evaluator.py`) backward compatibility and `hctt.py` unmodified.
- **`Research-002/tests/test_p63_1_hcttn_evaluator.py`:** 9 deterministic synthetic in-memory tests covering all 15 verification criteria.

## 2. Exact Test Results (WSL2 Ubuntu-22.04, Python 3.10.12)

- **Focused P63.1 Suite (`test_p63_1_hcttn_evaluator.py`):** `9 passed in 1.12s` (0 failed, 0 skipped).
- **Combined P62 + P63 Regression Suite:** `79 passed in 3.56s` (0 failed, 0 skipped).
- **Full `Research-002/tests` Suite (`/tmp/horos-p631-run`, cleaned up after run):** `709 passed, 6 failed, 1 warning in 164.03s (0:02:44)`. The 6 failures are pre-existing local WSL2 / Python 3.10.12 / `cryptography 3.4.8` environment failures (`test_p39_stage3_pilot.py::test_saved_episode_modes_belong_to_contact_mode_enum`, `test_p55_stage37c3_adversarial_validation.py::test_01_worker_identity_and_privilege_escalation_denial`, `test_p55_stage37c3_adversarial_validation.py::test_03_vault_invisibility_via_symlink_and_procfs`, `test_p56_stage37c4_cross_runtime_acceptance.py::test_11_comprehensive_vault_isolation_multi_route`, `test_p57_stage37c5_attestation_trust_closure.py::test_02_signature_tampering_and_public_key_substitution`, `test_p57_stage37c5_attestation_trust_closure.py::test_11_actual_protected_target_access_through_procfs`).

## 3. Limitations

- All P63.1 checks use synthetic in-memory fixtures; HCTT-N weights remain untrained (`TRAINING_PERMITTED = 0`), and no empirical performance claims are made.
- Unresolved benchmark decisions (Macro-F1 `0.85` vs `0.800/0.850` dual gate, mass `|a| > 0.05 m/s^2` conditioning) remain flagged in the report output without silent approval.
