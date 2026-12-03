# P63.8 — Remaining Implementation & Authorization Gaps

**Base Commit:** `21d0f71e25e020886bca2c82f05c252f72326f9e` (`origin/main`)

1. **`evaluate_final_holdout` Bootstrap Wiring (Blocked / Deferred):** `evaluate_final_holdout` remains locked (`FINAL_HOLDOUT_EVALUATION = BLOCKED`); it should receive the same `contact_mode_bootstrap` wiring only when Stage 4 holdout evaluation is explicitly authorized.
2. **`evaluate_strict_vs_masked` & `evaluate_frozen_baseline_on_dataset`:** Currently emit pooled `_compute_multiclass_f1` only; can be wired to `evaluate_mode_bootstrap` if per-horizon strict/baseline `LCB95` is required after `D-02` sign-off.
3. **Human Decisions `D-01`–`D-07`:** All remain `PENDING_HUMAN_SIGN_OFF` (`contracts.py` `0.85` target and `D-03` `|a| > 0.05 m/s^2` conditioning await sign-off).
4. **Governance & Holdout:** `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`, `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`, `FINAL_HOLDOUT_EVALUATION = BLOCKED`.
5. **Separate Tracks:** `HCTT-N` (`NOT_FROZEN`, `BLOCKED`) and `GR00T-G1` (`BLOCKED`) remain unimplemented and out of scope.
