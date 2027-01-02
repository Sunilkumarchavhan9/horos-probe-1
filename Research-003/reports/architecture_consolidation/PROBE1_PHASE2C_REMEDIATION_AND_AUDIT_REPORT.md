# HOROS PROBE-1 — Phase 2C: Data Contract Remediation & Predictive Architecture Report

**Date:** 2027-01-02
**Base Commit:** `945cca74371d02c1cbfe1dd6fc0b1490dbadae89` (`research/probe1-p23-live-isaac-qualification`)
**Status:** `IMPLEMENTATION_VERIFIED_OFFLINE_AWAITING_REVIEW` (no training, no checkpoint persistence, no commit/push)
**Governance Flags:** `training_permitted=0`, `offline_training_authorized=0`, `persistence_enabled=0`, `execution_authorized=0`

---

## 1. Summary of Engineering Changes

Updated `Research-003/src/probe1_world_model/predictive_dataset_pipeline.py` (backward-compatible; existing defaults unchanged):

1. **Velocity provenance contract (Task 1):**
   - Added `dq_source` (`"native_simulator"` vs `"finite_difference_derived"`), `dq_unit` (`"rad/s"`), `source_type` (`"simulator_generated"`), and timestamp interval validation (`dt_min_s`, `dt_max_s`, `uniform_dt`) to episode metadata.
   - Added `validate_velocity_contract()` — rejects mixed native/derived velocity sources by default, enforces `dq_unit == "rad/s"`, rejects non-positive timestamp intervals, and optionally enforces `require_native_dq=True`.
   - Original telemetry is preserved and never overwritten.
2. **Dataset diversity & eligibility audit (Task 4):**
   - Added `classify_dataset_eligibility()` reporting independent episode counts, source type, `dq_source`, `q/dq/ddq` ranges, contact vs non-contact frames, friction/`wrench_6d` mask availability, near-duplicate pairs (`q_rmse < threshold`), and per-episode eligibility labels with reasons.
3. **Residual constant-velocity prediction (Task 2):**
   - Added strictly causal `compute_const_vel_prior(hist_states, dt_s, future_horizon)` (`q_{t+h} = q_t + h·dt·dq_t`, `dq_{t+h} = dq_t`) and `apply_prediction_mode(..., prediction_mode="direct" | "residual_const_vel")`.
   - Verified zero residual produces the exact constant-velocity baseline; direct mode remains unchanged default.
4. **Configurable training improvements (Task 3):**
   - Added `weighted_gaussian_nll_loss(..., horizon_weights=None)` (uniform weights match unweighted NLL; validates positivity and length).
   - Added pure stateful `EarlyStoppingTracker(patience, min_delta)` (no I/O, counts non-finite loss as bad epoch).
   - Wired optional `prediction_mode`, `horizon_weights`, `early_stopping_patience`, and `early_stopping_min_delta` into `train_franka_hctt_predictive()` with backward-compatible defaults.

---

## 2. Dataset Diversity & Velocity-Provenance Eligibility (5 Real Episodes)

All 5 episodes are **Isaac Sim simulator-generated data** (`0` real physical-robot episodes).

| Episode ID | `dq_source` | `q_rmse` Note | Contact Frames | Friction / `wrench_6d` | Eligibility |
|---|---|---|---:|---|---|
| `phase043-modal-smoke-22_ep_pilot_0000` | `finite_difference_derived` | Near-duplicate of `smoke-26` (`0.0358 rad`) | `0` | Masked `False` | `ELIGIBLE_KINEMATICS_ONLY_DERIVED_DQ` |
| `phase043-modal-smoke-24_ep_pilot_0000` | `finite_difference_derived` | — | `0` | Masked `False` | `ELIGIBLE_KINEMATICS_ONLY_DERIVED_DQ` |
| `phase043-modal-smoke-26_ep_pilot_0000` | `finite_difference_derived` | Near-duplicate of `smoke-22` (`0.0358 rad`) | `0` | Masked `False` | `ELIGIBLE_KINEMATICS_ONLY_DERIVED_DQ` |
| `p16_nominal_approach_00` | `native_simulator` | Val split (immutable) | `15 / 400` | Masked `False` | `ELIGIBLE_NATIVE_DQ_NO_FRICTION` |
| `p16_nominal_approach_01` | `native_simulator` | Held-out test (immutable) | `79 / 400` | Masked `False` | `ELIGIBLE_NATIVE_DQ_NO_FRICTION` |

- `validate_velocity_contract()` strictly rejects mixing `smoke_*` (`finite_difference_derived`) with `p16_*` (`native_simulator`) unless explicitly opted in.
- Contact-force safety boundaries preserved: AC.37P5, AC.37P6, 14 safety parameters, live manifests, and hardware execution gates are **completely untouched**.

---

## 3. Inactive Controlled Experiment Matrix (`E1–E5`)

All 5 configs keep `training_permitted=0`, `offline_training_authorized=0`, `persistence_enabled=0`, `execution_authorized=0`, and preserve `p16_nominal_approach_01` as the immutable held-out test episode:

| Config File | Single-Variable Change |
|---|---|
| `Research-003/configs/phase2c_e1_direct_baseline_inactive.json` | Direct baseline (`dropout=0.0`, no early stopping) |
| `Research-003/configs/phase2c_e2_residual_const_vel_inactive.json` | `prediction_mode: "residual_const_vel"` |
| `Research-003/configs/phase2c_e3_residual_early_stop_inactive.json` | `early_stopping_patience: 6`, `min_delta: 0.001` |
| `Research-003/configs/phase2c_e4_residual_horizon_weighted_inactive.json` | Horizon-aware loss weights (short/mid emphasis) |
| `Research-003/configs/phase2c_e5_residual_regularized_inactive.json` | Compact regularized arch (`d_model=128, layers=2, dropout=0.15, wd=0.01`) |

---

## 4. Test Verification

| Suite | Result |
|---|---|
| Focused (`test_phase2c_remediation.py` + Phase 2 + Phase 1) | **`25 passed in 3.42s`** |
| Full `Research-003` regression | **`743 passed, 8 skipped in 46.71s`** (`+6`, `0` failed) |

---

## 5. Proposed Commit Scope (NOT Committed or Pushed)

- Modified: `Research-003/src/probe1_world_model/predictive_dataset_pipeline.py`
- New: `Research-003/tests/test_phase2c_remediation.py`
- New: `Research-003/configs/phase2c_e1_direct_baseline_inactive.json`
- New: `Research-003/configs/phase2c_e2_residual_const_vel_inactive.json`
- New: `Research-003/configs/phase2c_e3_residual_early_stop_inactive.json`
- New: `Research-003/configs/phase2c_e4_residual_horizon_weighted_inactive.json`
- New: `Research-003/configs/phase2c_e5_residual_regularized_inactive.json`
- New: `Research-003/reports/architecture_consolidation/PROBE1_PHASE2C_REMEDIATION_AND_AUDIT_REPORT.md`

---

## 6. Remaining Limitations

1. Only `2` real episodes currently have native simulator `dq_rad_s` (`ep00`, `ep01`); additional native-`dq` simulator episodes are required before running comparable training across `E1–E5`.
2. Zero training episodes currently contain separated per-filter normal + friction contact-force telemetry (`require_friction=True`), gated on separate owner approval of the 14 controlled-contact safety parameters.
3. No training, checkpoint persistence, or commit/push has been executed.
