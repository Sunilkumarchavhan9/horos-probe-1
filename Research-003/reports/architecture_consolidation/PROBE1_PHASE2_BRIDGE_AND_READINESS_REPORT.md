# HOROS PROBE-1 — Phase 2 Bridge & Predictive Research Readiness Report

**Date:** 2027-01-02  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Task A Commit (Verified on Remote):** `d0b17d1b155c6f822d5e4fa4c0717e277f70639c`  
**Status:** `PHASE2_BRIDGE_VERIFIED_OFFLINE` (No training, persistence, or live execution authorized)

---

## 1. Safety & Governance Flags

| Flag | Value |
|---|---|
| `TRAINING_PERMITTED` | `0` |
| `PERSISTENCE_ENABLED` | `0` |
| `EXECUTION_AUTHORIZED` | `0` |

- Zero cloud compute spent.
- Zero Modal jobs, GPU allocations, Isaac Sim launches, or live Franka experiments.
- Zero existing working implementations modified (`franka_hctt_world_model.py`, `unified_embodied_contract.py`, `franka_task_contract.py`, `isaac_live_scene.py` untouched).
- Earlier unrelated uncommitted files preserved untouched.

---

## 2. Task A — Phase 1 Secured on Remote

Committed and pushed **only** the 5 isolated Phase 1 `probe1_unified_embodied_v1.0` files in commit `d0b17d1b155c6f822d5e4fa4c0717e277f70639c` on `origin/research/probe1-p23-live-isaac-qualification`:

- `Research-003/src/probe1_world_model/unified_embodied_contract.py`
- `Research-003/tests/test_phase1_unified_embodied_contract.py`
- `Research-003/reports/architecture_consolidation/PROBE1_UNIFIED_CONTRACT_IMPLEMENTATION_REPORT.md`
- `Research-003/reports/architecture_consolidation/PROBE1_UNIFIED_CONTRACT_FIELD_REFERENCE.md`
- `Research-003/reports/architecture_consolidation/PROBE1_UNIFIED_CONTRACT_VALIDATION_REPORT.md`

---

## 3. Task B — Canonical Contract → `FrankaHCTTWorldModel` Bridge

Implemented `Research-003/src/probe1_world_model/unified_hctt_bridge.py` connecting `probe1_unified_embodied_v1.0` episodes to the existing `FrankaHCTTWorldModel` backbone (reusing Research-002 HCTT-256).

### Key Guarantees Verified
- **Causal windowing (`UnifiedCausalWindow`, `build_unified_causal_windows`):** Disjoint history `[t-H+1..t]` and future `[t+1..t+F]`; rejects non-monotonic timestamps (`ValueError`).
- **SI-unit & frame preservation:** Joint positions (`rad`), velocities (`rad/s`), actions (`rad`), timestamps (`ns`), and world-frame force vectors (`N`).
- **No fabricated 6-axis wrench:** `hist_wrenches` is passed as `None` with `hist_wrench_mask` all `False`; `FrankaHCTTWorldModel.forward()` confirms `optional_signal_availability["hist_wrenches"] is False`.
- **Strict missing-data masking:** Missing friction/resultant channels stay `NaN` with `False` masks and are never coerced to zero.
- **Actual `forward()` contract verified:**
  - `pred_next_states`: `(B, 20, 14)` finite float tensor.
  - `pred_state_logvar`: `(B, 20, 14)` finite float tensor.
  - `uncertainty_calibrated`: `False`.

### Test Correction Applied
- Fixed `test_causal_windows_and_hctt_forward_integration` in `tests/test_phase2_unified_hctt_bridge.py` to assert the real `FrankaHCTTWorldModel.forward()` return keys (`pred_next_states`, `pred_state_logvar`, `uncertainty_calibrated`, `optional_signal_availability`) instead of the nonexistent `pred_states`.

---

## 4. Task C — Predictive Research Preparation

Implemented offline evaluation & experiment-governance scaffolding:

- **Baselines:** `predict_persistence_baseline()` and `predict_constant_velocity_baseline()`.
- **Multi-horizon targets & metrics:** `evaluate_multistep_predictions()` across horizons `(1, 3, 5, 10, 20)` covering `q_rmse_rad`, `dq_rmse_rad_s`, `gaussian_nll`, and `contact_normal_rmse_n`.
- **Leakage prevention:** `audit_episode_split_isolation()` detects any episode overlap across train/val/test splits.
- **Inactive experiment configuration:** `Research-003/configs/phase2_predictive_experiment_config_inactive.json` (`status: DESIGN_ONLY_NOT_AUTHORIZED`, `training_permitted: 0`, `persistence_enabled: 0`, `execution_authorized: 0`, `seed: 3402026`).

---

## 5. Artifact SHA-256 Hashes (New Uncommitted Phase 2 Files)

| File | SHA-256 |
|---|---|
| `Research-003/src/probe1_world_model/unified_hctt_bridge.py` | `5F1F077A5563E4AFA82A25DACACF2F9F9DFF4EC19A3B4A660AEECFC824455774` |
| `Research-003/tests/test_phase2_unified_hctt_bridge.py` | `FE242ABB3818F16F03DE492B6CD8A1F0B495612734008C9FC5A179160FFC9BE5` |
| `Research-003/configs/phase2_predictive_experiment_config_inactive.json` | `4100C2DF066A6033EAF591D5DA55490B29021594318BC8B800BC3AB068DDED7F` |

---

## 6. Test Verification Results

| Suite | Command | Result |
|---|---|---|
| Focused Phase 1 + Phase 2 | `pytest tests/test_phase2_unified_hctt_bridge.py tests/test_phase1_unified_embodied_contract.py -q --tb=short` | **13 passed in 2.13s** |
| Full `Research-003` regression | `pytest tests -q --tb=short` | **731 passed, 8 skipped in 48.96s** (`+5` vs `726 passed, 8 skipped` baseline, `0` failed) |

---

## 7. Remaining Blockers Before Training / Live Execution

1. **0 / 14** controlled-contact safety parameters approved by the owner (`phase23ac37_first_contact_frozen_01.json` remains unapproved).
2. No live Franka controlled-contact episode collected yet under the verified AC.37P5/AC.37P6 four-wall sensor pipeline.
3. `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, and `EXECUTION_AUTHORIZED=0` remain active until explicit owner authorization.
4. Phase 2 bridge files above are currently uncommitted locally, pending owner approval to commit and push.
