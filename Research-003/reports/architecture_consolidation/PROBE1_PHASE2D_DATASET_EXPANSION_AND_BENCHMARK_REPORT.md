# HOROS PROBE-1 — Phase 2D: Native-DQ Dataset Expansion & Benchmark Readiness Report

**Date:** 2027-01-02
**Base Commit:** `151080ab72acfe676fb0c3b6fb12bc51e96fff6e` (`research/probe1-p23-live-isaac-qualification`)
**Status:** `DATASET_ENFORCEMENT_COMPLETE_AWAITING_COLLECTION_AUTHORIZATION`
**Governance Flags:** `training_permitted=0`, `offline_training_authorized=0`, `persistence_enabled=0`, `execution_authorized=0`

---

## 1. Task 1 — Dataset Eligibility Enforcement Implemented

Updated `split_episodes_to_windows()` in `Research-003/src/probe1_world_model/predictive_dataset_pipeline.py` (`+58 / -5` lines, backward-compatible defaults unchanged):

- Optional `enforce_velocity_contract=True` requires `episode_metas` (fails closed if missing or incomplete).
- Invokes `validate_velocity_contract(...)` **before** building any training windows (rejects mixed `native_simulator` / `finite_difference_derived` `dq` unless `allow_mixed_sources=True` is explicitly passed for documented kinematics-only experiments).
- Invokes `classify_dataset_eligibility(...)` and attaches both `velocity_contract` and `eligibility` reports to the return dict.
- Optional `near_duplicate_q_rmse_threshold` rejects **cross-split near-duplicate leakage** (`ValueError`), while permitting near-duplicates grouped inside the same split.
- Existing callers omitting `enforce_velocity_contract` behave identically.

---

## 2. Native-DQ Episode Inventory (Verified On Disk)

All `5` verified real episodes in `Research-003/experiments/` are **Isaac Sim simulator-generated data** (`0` real physical-robot episodes):

| Episode ID | Path | `dq_source` | Steps | Contact Frames | Friction / `wrench_6d` | Eligibility |
|---|---|---|---:|---:|---|---|
| `p16_nominal_approach_00` | `phase23u_verified_ep00/p16_nominal_approach_00.json` | **`native_simulator`** | 400 | `15` (peak `12.49 N`) | Masked `False` | `ELIGIBLE_NATIVE_DQ_NO_FRICTION` |
| `p16_nominal_approach_01` | `phase23z_verified_ep01/p16_nominal_approach_01.json` | **`native_simulator`** | 400 | `79` (peak `496.85 N`) | Masked `False` | `ELIGIBLE_NATIVE_DQ_NO_FRICTION` |
| `phase043-modal-smoke-22_ep_pilot_0000` | `phase043_modal_smoke_22_artifacts/.../ep_pilot_0000_telemetry.json` | `finite_difference_derived` | 400 | `0` | Masked `False` | `ELIGIBLE_KINEMATICS_ONLY_DERIVED_DQ` |
| `phase043-modal-smoke-24_ep_pilot_0000` | `phase043_modal_smoke_24_artifacts/.../ep_pilot_0000_telemetry.json` | `finite_difference_derived` | 400 | `0` | Masked `False` | `ELIGIBLE_KINEMATICS_ONLY_DERIVED_DQ` |
| `phase043-modal-smoke-26_ep_pilot_0000` | `phase043_modal_smoke_26_artifacts/.../ep_pilot_0000_telemetry.json` | `finite_difference_derived` | 400 | `0` | Masked `False` | `ELIGIBLE_KINEMATICS_ONLY_DERIVED_DQ` |

- **Native-DQ episodes confirmed:** **exactly 2** (`ep00`, `ep01`). No additional hidden native-DQ episodes exist.
- **Near-duplicate pair:** `smoke_22` vs `smoke_26` (`q_rmse = 0.0358 rad < 0.05 rad`).

---

## 3. Simulator Native-DQ Data-Generation Specification (For Owner Approval — NOT Executed)

Reuses existing `phase21_episode_collector.py` / `phase23p_single_episode_collector.py` (`p16_telemetry_frames` schema, Isaac Sim `5.1.0`, `physics_dt_s = 0.002 s`, `decimation = 5`, `control_hz = 100 Hz`, native `dq_rad_s` + `timestamp_ns` + `q_rad` + `q_target_rad`):

- **Free-space / approach trajectories (no contact, zero risk to 14 contact parameters):**
  - Varied initial joint configurations (within safe workspace envelope).
  - Multiple motion speeds (`0.5×`, `1.0×`, `1.5×` nominal) and acceleration/deceleration profiles.
  - Varied goal offsets (`±x, ±y, +z` hover targets).
  - Safe disturbance/recovery via step-change `q_target` commands in free space.
- **Contact scenarios:** Strictly separated into a **separate approval-dependent track** requiring owner closure of the `14` controlled-contact safety parameters before execution.
- **Provenance:** Every generated episode records `source_sha256`, `dq_source="native_simulator"`, `dq_unit="rad/s"`, uniform `dt_s=0.01`, simulator image digest, and random seed.

---

## 4. Proposed Episode-Disjoint Benchmark Splits

Because only `2` native-DQ episodes exist today (`ep00` val, `ep01` test), **zero native-DQ training episodes exist yet** (`0` native train / `1` val / `1` test).

**Minimum viable split once approved native-DQ free-space collection completes:**
- **Train:** `≥ 12–20` diverse native-DQ episodes (spanning speed/offset/direction regimes; no near-duplicates leaked into val/test).
- **Val:** `p16_nominal_approach_00` (immutable) + `≥ 2–3` new held-out native-DQ episodes.
- **Test:** `p16_nominal_approach_01` (**immutable historical reference**) + `≥ 2–3` new held-out native-DQ episodes.
- **Enforcement:** `split_episodes_to_windows(..., enforce_velocity_contract=True, require_native_dq=True, near_duplicate_q_rmse_threshold=0.05)`.

---

## 5. Contact Telemetry Readiness (AC.37P5 / AC.37P6 — Untouched)

- AC.37P4 (`SENSOR_QUALIFICATION_PASSED`) and AC.37P6 Run 02 (`FOUR_WALL_SENSOR_QUALIFICATION_PASSED`, `[1, 1, 4, 3]` at `500 Hz`) verified isolated normal (`force_matrix_w`) + friction (`friction_forces_w`) measurements.
- Historical `ep00`/`ep01` have aggregate 3D `contact_force_n` only — **no separated per-filter friction** and **no `wrench_6d`** (strictly masked `False`).
- All `14` controlled-contact safety parameters and live manifests remain **untouched and unapproved**.

---

## 6. E1–E5 Readiness Assessment (All Inactive)

| Exp | Config | Ready Once Native-DQ Dataset Exists? | Hypothesis / Falsifiable Criterion |
|---|---|---|---|
| `E1` | `phase2c_e1_direct_baseline_inactive.json` | Yes | Direct anchor baseline; replicates Phase 2 failure |
| `E2` | `phase2c_e2_residual_const_vel_inactive.json` | Yes | Residual over const-vel beats `E1` and matches/beats const-vel on `h5–h20` |
| `E3` | `phase2c_e3_residual_early_stop_inactive.json` | Yes | Early stopping (`patience=6`) prevents post-epoch-1 NLL divergence |
| `E4` | `phase2c_e4_residual_horizon_weighted_inactive.json` | Yes | Horizon weights sharpen `h1–h5` RMSE and calibration vs `E3` |
| `E5` | `phase2c_e5_residual_regularized_inactive.json` | Yes | Compact arch (`d_model=128, dropout=0.15, wd=0.01`) improves held-out NLL/coverage |

---

## 7. Test Verification

| Suite | Result |
|---|---|
| Focused Phase 1 + 2 + 2C + 2D | **`30 passed in 3.87s`** |
| Full `Research-003` regression | **`748 passed, 8 skipped in 46.54s`** (`+5`, `0` failed) |
| `git diff --check` | Clean (zero whitespace errors) |

---

## 8. Proposed Git Commit Scope (NOT Committed or Pushed)

- Modified: `Research-003/src/probe1_world_model/predictive_dataset_pipeline.py`
- New: `Research-003/tests/test_phase2d_dataset_enforcement.py`
- New: `Research-003/reports/architecture_consolidation/PROBE1_PHASE2D_DATASET_EXPANSION_AND_BENCHMARK_REPORT.md`
