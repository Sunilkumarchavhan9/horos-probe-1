# HOROS PROBE-1 — P63.1.1 HCTT-N Evaluator Review Fixes Report

**Branch:** `fix/probe1-p6311-evaluator-review`  
**Governance State:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

## 1. PR #60 CodeRabbit Findings Closed

1. **Prediction Shape Validation (`hctt_n_evaluator.py`):** `_validate_predictions_dict` now validates `delta_state.ndim == 3` and `contact_forces.ndim == 4` before indexing dimensions, raising `ContractViolationError` instead of `IndexError`.
2. **Reference-Time vs. Future-Step Contact Activity (`hctt_n_evaluator.py`):** Replaced `_resolve_contact_mask_2d_and_3d` with `_resolve_reference_and_future_contact_masks`. Static heads (`time_to_slip`, `friction_estimates`, `compliance_estimates`), `contact_topology_counts`, and `contact_loss_prob` strictly use the 2D reference-time mask (`(B, N_max)`), while `contact_forces` and `contact_mode_probs` use the 3D future-step mask (`(B, H_fut, N_max)`) combined with `future_valid_mask`.
3. **AUROC Scalability (`evaluator.py`):** Replaced the `O(n_pos * n_neg)` pairwise difference matrix in `_compute_auroc` with a tie-aware `O(n log n)` time, `O(n)` memory Mann-Whitney U rank calculation via `scipy.stats.rankdata(..., method="average")`, preserving exact tie handling and 4-decimal rounding.
4. **History vs. Future Mask Interpretation (`hctt_n_evaluator.py`):** In `evaluate_model`, any 3D `contact_mask` passed to the model is always treated as history `(B, T_hist, N_max)` regardless of whether `T_hist == H_fut`, using `contact_mask[:, -1, :]` as the reference-time mask; `future_contact_mask` is used exclusively for per-future-step scoring. `evaluate_predictions` now requires a 2D reference-time `contact_mask` and accepts `future_contact_mask` separately.

## 2. Exact Test Results (WSL2 Ubuntu-22.04, Python 3.10.12)

- **Focused P63.1 + P63.1.1 (`test_p63_1_hcttn_evaluator.py` + `test_p63_1_1_evaluator_review_fixes.py`):** `19 passed in 1.52s`.
- **Combined P62 + P63 Regression Suite:** `89 passed in 3.91s`.
- **Full `Research-002/tests` Suite (`/tmp/horos-p6311-run`, cleaned up after run):** `719 passed, 6 failed, 1 warning in 170.89s (0:02:50)`. The 6 failures are the known pre-existing local WSL2 / Python 3.10.12 / `cryptography 3.4.8` environment failures (`test_p39_stage3_pilot.py::test_saved_episode_modes_belong_to_contact_mode_enum`, `test_p55_stage37c3_adversarial_validation.py::test_01_worker_identity_and_privilege_escalation_denial`, `test_p55_stage37c3_adversarial_validation.py::test_03_vault_invisibility_via_symlink_and_procfs`, `test_p56_stage37c4_cross_runtime_acceptance.py::test_11_comprehensive_vault_isolation_multi_route`, `test_p57_stage37c5_attestation_trust_closure.py::test_02_signature_tampering_and_public_key_substitution`, `test_p57_stage37c5_attestation_trust_closure.py::test_11_actual_protected_target_access_through_procfs`).
