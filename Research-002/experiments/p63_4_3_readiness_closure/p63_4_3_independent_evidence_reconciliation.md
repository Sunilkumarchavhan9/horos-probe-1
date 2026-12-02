# P63.4.3 — Independent Evidence Reconciliation

**Base Commit:** `40c5eb8` (`origin/main`)  
**Sources Reconciled:** P63.4.1 (`Research-002/experiments/p63_4_1_review_and_qualification/`), P63.4.2 (`Research-002/experiments/p63_4_2_contract_reconciliation/`), `Research-002/src/world_model_vnext/dataset.py`, `Research-002/src/world_model_vnext/evaluator.py`  
**Holdout Access:** `final_holdout/` was **NOT** accessed; `final_test` identifiers were **NOT** inspected.

---

## 1. Epistemic Classification Legend

Every claim below is tagged with its exact verification basis:

| Tag | Meaning |
|---|---|
| **[VERIFIED-CODE/TEST]** | Directly verified in `Research-002/src/` implementation and/or recorded `pytest` runs on `origin/main` |
| **[VERIFIED-AUDIT]** | Directly verified in recorded non-holdout JSON/Markdown audit artifacts (`p63_4_1_dataset_qualification.json`, `p63_4_2_dataset_qualification.json`) |
| **[PROPOSED-UNIMPLEMENTED]** | Specified in research/decision documents (`p63_4_*`), not yet implemented in source code |
| **[BLOCKED]** | Blocked by missing dataset, missing simulator/hardware, or governance authorization (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`) |

---

## 2. Dataset Schemas, Dimensions, Episode Counts, and Lengths

| Dataset | Task | Episodes | $T$ | State Dim | Action Dim | Sampling | Status |
|---|---|---:|---:|---:|---:|---|---|
| `stage3_production/training` | `peg_in_hole` | 500 | 30 | 15D | 6D | `dt_s = 0.01 s` (`100.0 Hz`) | **[VERIFIED-AUDIT]** (HCTT-256 schema compatible) |
| `stage3_production/training` | `compliant_prelift` | 500 | 20 | 23D | 5D | `dt_s = 0.01 s` (`100.0 Hz`) | **[VERIFIED-AUDIT]** (HCTT-256 schema compatible) |
| `stage35_production/prelift_long/training` | `compliant_prelift` | 500 | 40 | 23D | 5D | `dt_s = 0.01 s` (`100.0 Hz`) | **[VERIFIED-AUDIT]** (HCTT-256 schema compatible) |
| HCTT-N multi-$N$ dataset (`N in {3,4,5}`) | — | 0 | — | 23D | 12D (`NOT_FROZEN`) | — | **[BLOCKED]** (no dataset/sim exists) |
| `GR00T-G1` (`E1` / `E2`) | — | 0 local `.h5` | — | 29-DoF / 26D / RGB | — | `30 Hz` RGB / `100 Hz` proprio | **[BLOCKED]** (`0` local `.h5`, no tactile/F-T) |

---

## 3. `AuditTargetLoader` Joins, Split Membership, and Disjointness (Non-Holdout Only)

- **`stage3_production` (`1,000` episodes):** **[VERIFIED-AUDIT]**
  - `AuditTargetLoader` joins: `1,000 / 1,000` (`missing = 0`).
  - `stage34_episode_split_manifest.json` (`sha256: 6b34cd67029bb1fae6692b82a74571801797f7b84a89130955f6e8f3c7633c2d`): `train = 700`, `val = 100`, `calib = 100`, `test = 100`; `verify_split_manifest_disjointness` passed.
- **`stage35_production/prelift_long` (`500` episodes):** **[VERIFIED-AUDIT]**
  - `AuditTargetLoader` joins: `500 / 500` (`missing = 0`).
  - `stage35_final_split_manifest.json` (`sha256: 3a12c74d894e062bfc530f10d93eab38fc08616fed6803733f3182114c2e4d64`):
    - Non-holdout `prelift_long` membership: `train = 348`, `val = 76`, `calib = 76`, `exploratory_baseline_quarantined = 0`, `permitted_test_split = 0` (`348 + 76 + 76 = 500`).
    - Duplicate `sample_id`s in `prelift_long`: `0`.
    - Non-holdout manifest `sample_id` / `seed` overlaps: `0` / `0`.
    - Cross-dataset overlap with `stage3_production` (`sample_id` / `seed`): `0` / `0`.
    - `final_test`: `SEALED_UNTIL_AUTHORIZED_STAGE4_EVAL` (`final_test_inspected: false`).

---

## 4. Supported Temporal Horizons (Corrected P63.4.3 Arithmetic)

Under `window_mode="strict_unpadded"`, `history_horizon=10`, `future_horizon=20` **[VERIFIED-CODE/TEST]** & **[VERIFIED-AUDIT]**:

- `stage3_production` (`peg_in_hole`, $T=30$): $H_{\max} = 21$; `F=1`: `10,500`; `F=20`: `1,000`; supported horizons `[1, 3, 5, 10, 20]`.
- `stage3_production` (`compliant_prelift`, $T=20$): $H_{\max} = 11$; `F=1`: `5,500`; `F=20`: `0`; supported horizons `[1, 3, 5, 10]` ($H=20$ unsupported).
- `stage35_production/prelift_long` (`compliant_prelift`, $T=40$): $H_{\max} = 31$; `F=1`: `15,500`; `F=20`: `6,000`; supported horizons `[1, 3, 5, 10, 20]`.

---

## 5. HCTT-256 Readiness vs. HCTT-N Readiness

| Track | Schema | Data & Windows | Provenance (Non-Holdout) | Evaluator | Training / Execution |
|---|---|---|---|---|---|
| **HCTT-256** | **READY** **[VERIFIED-AUDIT]** | **READY** for `[1,3,5,10,20]` on Peg-in-Hole & PreLift Long; `[1,3,5,10]` on Stage 3 PreLift **[VERIFIED-AUDIT]** | **VERIFIED** (`1,000/1,000` + `500/500`, `0` overlaps) **[VERIFIED-AUDIT]** | Point estimates ready; **`LCB95` bootstrap missing** **[PROPOSED-UNIMPLEMENTED]** | **`NOT_AUTHORIZED`** (`TRAINING_PERMITTED = 0`) **[BLOCKED]** |
| **HCTT-N** | `12D` action **`NOT_FROZEN`** **[PROPOSED-UNIMPLEMENTED]** | `0` multi-$N$ episodes **[BLOCKED]** | N/A **[BLOCKED]** | `HCTTNReadOnlyEvaluator` implemented; `inertia` = `UNSUPPORTED` **[VERIFIED-CODE/TEST]** | **`BLOCKED`** **[BLOCKED]** |

---

## 6. Evaluator Capabilities vs. Missing Statistical Procedures

- **Implemented in `Research-002/src/world_model_vnext/evaluator.py` [VERIFIED-CODE/TEST]:**
  - `_compute_multiclass_f1` computes `macro_f1_all_5` (exposed as `mode_macro_f1_all_5` in reports), `macro_f1_present_modes`, and `per_class` (`mode_id`, `support`, `precision`, `recall`, `f1`) over operational modes `0..4`, scoring zero-support classes as `0.0` in `macro_f1_all_5`.
  - Regression test suites (`test_p43`, `test_p45`, `test_p48`, `test_p49`, `test_p50`, `test_p62_*`, `test_p63_*`) passed (`189 passed` recorded in P63.4.2).
- **Missing / Not Implemented [PROPOSED-UNIMPLEMENTED]:**
  - Episode-level stratified cluster bootstrap lower confidence bound ($\text{LCB}_{95\%}$) for `macro_f1_all_5` (see `p63_4_3_statistical_readiness_gaps.md`).
  - Dynamic-segment conditioning (`|a| > 0.05 m/s^2`) for mass identification `R^2` in `HCTTReadOnlyEvaluator` / benchmark pipeline (pending D-03 sign-off).
