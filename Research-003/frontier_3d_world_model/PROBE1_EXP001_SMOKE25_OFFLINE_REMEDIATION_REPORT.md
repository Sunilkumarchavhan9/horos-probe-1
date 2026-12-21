# PROBE-1 EXP-001 — Smoke-25 Final Offline Remediation Report

**Recommendation:** **`GO_FOR_OWNER_REVIEW_AND_COMMIT`** *(all 361 tests passing; NOT committed, pushed, or executed live per instructions)*  
*(Offline remediation only; no commit, push, Modal jobs, live Isaac Sim, training, or Pilot-03 executed.)*

---

## 1. Revised Predicate Implemented (`franka_peginhole_controller.py`)

```python
decay_active = (radial_err <= 0.035) and (vs_n > 0.005) and (dot_cond or mag_cond)
```

- Preserved `q_ref_braking_decay = 0.80`, all controller gains (`kp=7.5`, `kv=0.35`, `k_null=1.5`), safety thresholds, joint clamps, telemetry schema, and frozen GRU SHA-256 (`b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468`).
- Explicit reason telemetry: `outside_braking_zone`, `low_speed`, `near_target_braking_dot`, `near_target_braking_mag`, `not_braking`, `xy_damping_inactive`, `first_step_init`.

---

## 2. Final Offline Comparison (vs. Smoke-22 & Smoke-24)

| Configuration | `decay_steps` | `far_field_decays` (`>35 mm`) | `min_err` (mm) | `final_err` (mm) | `peak_err` (mm) | `max_v` (m/s) | `acc_clip` | `SAFE_HOVER` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Smoke-22 baseline** (`decay=1.0`) | `0` | `0` | `5.019` | `24.383` | `164.79` | `0.1232` | `2` | `0` |
| **Smoke-25 (`<=35mm & mag_only`, prior)** | `61` | `0` | `1.279` | `10.588` | `164.79` | `0.1232` | `33` | `97` |
| **Smoke-25 final (`<=35mm & (dot OR mag)`)** | **`163`** | **`0`** | **`0.143`** | **`0.727`** | `164.79` | `0.1232` | `28` | **`77`** |
| **Smoke-24 live telemetry replay (final)** | **`0`** | **`0`** | — | — | — | — | — | — |

- **Smoke-25 Plant Reason Counts:** `{'first_step_init': 1, 'outside_braking_zone': 145, 'not_braking': 67, 'near_target_braking_dot': 95, 'near_target_braking_mag': 68, 'low_speed': 23, 'xy_damping_inactive': 1}`.
- **Smoke-24 Replay Reason Counts:** `{'first_step_init': 1, 'outside_braking_zone': 396, 'not_braking': 2, 'xy_damping_inactive': 1}` (down from **`215/400`** far-field `braking_dot` activations in live Smoke-24).
- **Improvement:** **`33.5×`** lower final error than Smoke-22 baseline (`24.383 -> 0.727 mm`), **`14.6×`** lower than `mag`-only (`10.588 -> 0.727 mm`), reaches **`0.143 mm < 0.2925 mm`** fine-alignment threshold, and eliminates **100%** of far-field activations.

---

## 3. Regression & Validation Results

- **Focused Smoke-23 / Smoke-24 / Smoke-25 Suites:** **`10 passed in 6.67s`** (exit code `0`).
  - Covers: zero decay outside `35 mm`, `near_target_braking_dot` activation inside `35 mm`, `near_target_braking_mag` activation inside `35 mm`, `not_braking` when neither holds, Smoke-24 telemetry replay (`0` far-field activations), decaying oscillation & `< 0.2925 mm` convergence, and preserved invariants.
- **Complete `Research-003/tests` Suite:** **`361 passed, 3 skipped in 20.31s`** (exit code `0`).
- **`git diff --check`:** clean (exit code `0`).

---

## 4. Modified / Created Files (Uncommitted — Held for Owner Review)

- `Research-003/src/probe1_3d/franka_peginhole_controller.py`
- `Research-003/tests/test_smoke24_preflight.py`
- `Research-003/tests/test_smoke25_gated_qref_decay.py`
- `Research-003/frontier_3d_world_model/PROBE1_EXP001_SMOKE25_OFFLINE_REMEDIATION_REPORT.md`

**Stop Statement:** No commit, push, Modal job, live Isaac Sim, training, or Pilot-03 executed. Stopped for owner review.
