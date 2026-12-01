# HOROS PROBE-1 — P63.0 Implementation Readiness Report

## 1. Software Verification Results

### Focused P63.0 Suite
- **Command:** `PYTHONPATH=Research-002:Research-002/src python3 -m pytest Research-002/tests/test_p63_variable_contact_benchmark.py -v`
- **Environment:** WSL2 Ubuntu-22.04 (`Python 3.10.12`, `pytest 9.2.0`)
- **Result:** `11 passed in 1.26s` (0 failed, 0 skipped)
- **Covered Checks:**
  - `N in {3, 4, 5}` variable contact configurations and exact 12-head output shapes + inactive-contact masking.
  - Contact permutation invariance (`< 1e-5`) and equivariance (`< 1e-5`).
  - Transient impact peak preservation (`> 1 ms` spike at 1000 Hz preserved in `peak_normal_forces_100hz` + `slip_onset_flags_100hz`).
  - Causal future-action windowing (bitwise equality for horizons `0..4` when `future_actions[:, 5:]` perturbed) and privileged metadata rejection (`ContractViolationError`).
  - Multi-horizon episode-level MSE reduction and segment-conditioned `R^2`.
  - OOD AUROC, 5-class Macro-F1, calibration ECE/Brier, and finite-sample split-conformal coverage (`n=60, alpha=0.10 -> rank 55`).
  - Deterministic SHA-256 benchmark manifest generation and Stage 3.5 quarantine guard rejection.

### Relevant Research-002 World-Model & Evaluation Regression Suite
- **Command:** `PYTHONPATH=Research-002:Research-002/src python3 -m pytest Research-002/tests/test_p63_variable_contact_benchmark.py Research-002/tests/test_p62_variable_contact_world_model.py Research-002/tests/test_p62_2_hcttn_integrity.py Research-002/tests/test_p62_3_physical_identifiability.py Research-002/tests/test_p62_3_1_review_followup.py Research-002/tests/test_p62_3_2_final_integrity.py Research-002/tests/test_p43_stage34_hctt_pipeline.py Research-002/tests/test_p45_stage36_holdout_quarantine.py Research-002/tests/test_p49_stage37_evaluation_protocol.py -q`
- **Result:** `112 passed in 163.34s (0:02:43)` (0 failed, 0 skipped)

## 2. Readiness Assessment

- **Software & Protocol Readiness:** Ready at the contract and unit-verification level (`112/112` world-model, identifiability, quarantine, evaluation-protocol, and P63 benchmark tests pass).
- **Remaining Blockers Before Training / Empirical Evaluation:**
  1. Human sign-off on unresolved decisions #1 (`Macro-F1 0.85` vs `0.800/0.850` dual gate) and #2 (mass $R^2$ $|\ddot{x}| > 0.05\text{ m/s}^2$ conditioning).
  2. Extending `HCTTReadOnlyEvaluator` (`evaluator.py`) to natively score `HCTTNWorldModel` 12-head outputs across $N \in \{3, 4, 5\}$ when authorized.
  3. Formal user authorization unlocking `TRAINING_PERMITTED = 1` and `EXECUTION_AUTHORIZED = 1`, and later `NEW_HOLDOUT_GENERATION` for blind evaluation.

*Note: All P63.0 tests use small synthetic in-memory fixtures to verify software contracts and metric formulas; no scientific or empirical performance claims are made.*
