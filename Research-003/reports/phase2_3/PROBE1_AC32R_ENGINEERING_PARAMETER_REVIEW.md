# HOROS PROBE-1 — AC.32R Engineering Parameter Review

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_DECISIONS`** *(all 8 parameters remain `REQUIRES_ENGINEERING_APPROVAL`)*  
**Baseline AC.32 Config (unchanged):** `Research-003/configs/phase23ac32_contact_touch_01.json` (`b3b7afdea2b276c2bf09bc57671360d08b5fdfbec997258da6b2fe673ab894c3`)  
**Review Candidate Config:** `Research-003/configs/phase23ac32r_contact_touch_candidate_01.json` (`af00f7230699c1733de26ec3c5977f22c32d3b5d5d1b3c529b055cfae13734d7`)

## Decision Matrix (All 8 Parameters)

| # | Parameter | Current Proposed | Unit | Source Evidence / Meaning | Key Safety Risk / Uncertainty | Status |
|---:|---|---:|---|---|---|---|
| 1 | `contact_force_threshold_n` | `0.5` | N | Inherited from V2.1 default (`franka_peginhole_controller_v2_1.py:87`). Triggers `CONTACT_DETECTION` when valid force norm `>= threshold`. | True contact sensor noise floor under load is unmeasured (AC.31 saw `0.0 N` everywhere in free air). | `REQUIRES_ENGINEERING_APPROVAL` |
| 2 | `abort_force_threshold_n` | `25.0` | N | Inherited from V2.1 `excessive_force_threshold_n` (`franka_peginhole_controller_v2_1.py:88`). AC.8 owner threshold remains `None`. | Checks both 100 Hz control norm and 500 Hz substep peak. Not derived from Franka hardware damage limit; rigid-body impacts may exceed 25 N instantly (see `ep01`: 38–497 N). | `REQUIRES_ENGINEERING_APPROVAL` |
| 3 | `descent_step_m` | `0.0010` | m/step | Inherited from V2.1 `z_step_limit_m` (`0.0010 m`). At `100 Hz` (`dt=0.01 s`), **`0.0010 m/step = 0.10 m/s`**. | **HIGH RISK FLAG:** `0.10 m/s` matches `ep01` step 210 impact velocity (`-0.0989 m/s`) that produced the **`496.850404 N` `+Z` spike**. Must be lowered by owner or explicitly accepted. | `REQUIRES_ENGINEERING_APPROVAL` |
| 4 | `max_below_rim_m` | `0.0` | m | Stops descent at `hole_z = 0.035 m` (`z_min_allowed = hole_z - max_below_rim_m`). | Prevents deep penetration, but if peg lands centered inside the `0.00045 m` bore clearance (`hole_r=0.01045`, `peg_r=0.010`), zero wall contact could occur. | `REQUIRES_ENGINEERING_APPROVAL` |
| 5 | `max_descent_steps` | `40` | steps | Bounded timeout for `CONTROLLED_DESCENT`. | Must be coupled to the owner's chosen `descent_step_m` so the `0.008 m` fine-hover-to-rim travel completes with settling margin (`ceil(0.008 / descent_step_m) + margin`). | `REQUIRES_ENGINEERING_APPROVAL` |
| 6 | `contact_hold_steps` | `5` | steps | Zero-delta hold after `CONTACT_DETECTION` (`50 ms` = `25` substeps at `500 Hz`). | Adequate for multi-substep load characterization; unapproved for live rim contact duration. | `REQUIRES_ENGINEERING_APPROVAL` |
| 7 | `retract_clearance_m` | `0.008` | m | Matches V2.1 `fine_hover_clearance_m` (`z = 0.043 m` above `0.035 m` rim). | Low risk; returns peg cleanly above the rim without full re-approach. | `REQUIRES_ENGINEERING_APPROVAL` |
| 8 | `descent_requires_fine_alignment` | `false` | bool | `false` allows descent within `4.0 mm` coarse alignment (guarantees rim touch for `force_matrix_w` validation); `true` demands `0.2925 mm` fine alignment (bore entry). | `false` is strongly aligned with a rim-touch *sensor validation* run; `true` tests insertion instead. | `REQUIRES_ENGINEERING_APPROVAL` |

## Kinematic Reference Table for `descent_step_m` (Owner Choice Only — No Value Approved Here)
At fixed `control_hz = 100 Hz` (`dt = 0.01 s`) and `0.008 m` fine-hover-to-rim travel:

| `descent_step_m` (m/step) | Nominal Vertical Speed (m/s) | Min Steps for `0.008 m` | Context vs Historical `ep01` |
|---:|---:|---:|---|
| `0.0010` *(current AC.32)* | **`0.100`** | `8` | Matches `ep01` step 210 (`-0.0989 m/s` → `496.85 N` spike) |
| `0.0004` | `0.040` | `20` | Near `ep01` step 237 (`-0.0395 m/s` → `52.17 N` spike) |
| `0.0002` | `0.020` | `40` | Near `ep01` step 384 (`-0.0229 m/s` → `38.34 N` spike) |
| `0.0001` | `0.010` | `80` | 10× slower than `ep01` peak impact; untested in Isaac Sim |
| `0.00005` | `0.005` | `160` | 20× slower than `ep01` peak impact; requires longer `max_descent_steps` |

## Validation & Test Coverage
All 8 parameters have offline validation tests in `Research-003/tests/test_phase23ac32_contact_touch.py` and `Research-003/tests/test_phase23ac32r_engineering_review.py` (invalid/negative/NaN rejection, boundary enforcement, registry status checks).

## Approval Rule
No parameter above is approved by this report. Each requires explicit owner sign-off in `PROBE1_AC32R_OWNER_DECISION_CHECKLIST.md`.
