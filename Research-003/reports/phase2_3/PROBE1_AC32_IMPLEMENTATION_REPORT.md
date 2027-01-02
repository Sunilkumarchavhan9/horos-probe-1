# HOROS PROBE-1 — AC.32 Implementation Report

**Date:** 2027-01-01  
**Final State:** **`READY_FOR_OWNER_REVIEW`** *(NOT `READY_TO_EXECUTE`)*  
**Repository / Branch:** `Sunilkumarchavhan9/horos-probe-1` / `research/probe1-p23-live-isaac-qualification`  
**Initial & Final HEAD (unchanged):** `03f726194a9dbdbc606efef643f758d95ce4ac9c`  
**Live Execution / Spending:** Zero Modal jobs, zero GPU allocations, zero Isaac Sim runs, `$0.00` spent, zero commits/pushes.

## 1. Files Inspected (Read-Only, Unmodified)
- `Research-003/src/probe1_3d/franka_peginhole_controller_v2_1.py` (V2.1 preserved untouched)
- `Research-003/src/probe1_3d/isaac_live_scene.py` (`extract_filtered_peg_wall_contact_force`)
- `Research-003/configs/phase23ac13_v21_telemetry_01.json`
- `Research-003/src/probe1_world_model/phase23ac29_diagnostic_artifact.py`
- `Research-003/reports/phase2_3/PROBE1_AC31_CONTACT_DIAGNOSTIC_EXECUTION_REPORT.md` (unmodified evidence)
- `Research-003/experiments/phase23z_verified_ep01/p16_nominal_approach_01.json` (unmodified evidence)
- Scratch `ac31_contact_diagnostic_payload.json` (unmodified evidence)

## 2. New Files Created for AC.32
| File | Purpose |
|---|---|
| `Research-003/src/probe1_3d/franka_contact_touch_diagnostic_ac32.py` | Isolated AC.32 controlled contact-touch controller (SHA-256: `eb701d6967893e13de73d986fd62a6c3f7b92427f754c4026e34e2593745221e`) |
| `Research-003/src/probe1_world_model/phase23ac32_force_telemetry_analysis.py` | Offline 500 Hz / 100 Hz force telemetry & spike analyzer |
| `Research-003/configs/phase23ac32_contact_touch_01.json` | Proposed frozen AC.32 config (canonical SHA-256: `b3b7afdea2b276c2bf09bc57671360d08b5fdfbec997258da6b2fe673ab894c3`) |
| `Research-003/tests/test_phase23ac32_contact_touch.py` | 8 offline unit tests covering all AC.32 state/safety/telemetry scenarios |
| `Research-003/reports/phase2_3/PROBE1_AC32_FORENSIC_INVESTIGATION_REPORT.md` | AC.31 root-cause & sensor semantics forensics |
| `Research-003/reports/phase2_3/PROBE1_AC32_CONTROLLED_CONTACT_DIAGNOSTIC_SPEC.md` | AC.32 stage machine, guards, and approval table |
| `Research-003/reports/phase2_3/PROBE1_AC32_FORCE_TELEMETRY_ANALYSIS.md` | Measured AC.31 vs historical `ep01` force telemetry report |
| `Research-003/reports/phase2_3/PROBE1_AC32_IMPLEMENTATION_REPORT.md` | This report |

## 3. Offline Test Results
- **Focused AC.32 suite:** `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests/test_phase23ac32_contact_touch.py -v` → **`8 passed in 1.51s`** (0 failed).
  - Caught and fixed one `float32` vs `float64` rim-envelope boundary bug (`z_min_allowed + 1e-6` tolerance in `franka_contact_touch_diagnostic_ac32.py`).
- **Full `Research-003` regression suite:** `PYTHONPATH=src .venv-torch/Scripts/python.exe -m pytest tests -q --tb=short` → **`644 passed, 8 skipped in 49.10s`** (0 failed; +8 vs prior `636 passed, 8 skipped` baseline).

## 4. Launch-Readiness Checklist (Pending Owner Review)
- [x] AC.31 forensic root cause verified from source & raw `500 Hz` payload.
- [x] Isolated AC.32 controller implemented without modifying V1, V2, or V2.1.
- [x] Offline force telemetry analyzer validated against both AC.31 and `ep01`.
- [x] Focused offline unit tests passing (`8/8`).
- [x] Proposed frozen AC.32 config hashed (`b3b7afdea2b276c2bf09bc57671360d08b5fdfbec997258da6b2fe673ab894c3`).
- [x] `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0`, `retries=0`.
- [ ] **Owner engineering approval** of the 8 `REQUIRES_ENGINEERING_APPROVAL` parameters below.
- [ ] **Owner decision** on wiring `FrankaContactTouchDiagnosticAC32` into a live diagnostic runner path (not yet wired so live execution cannot accidentally run it).
- [ ] **Fresh single-run owner authorization** bound to the final frozen AC.32 config SHA-256.

## 5. Unresolved Engineering Decisions (`REQUIRES_ENGINEERING_APPROVAL`)
1. `contact_force_threshold_n` (proposed `0.5 N`, inherited from V2.1)
2. `abort_force_threshold_n` (proposed `25.0 N`, inherited from V2.1; AC.8 owner threshold remains `None`)
3. `descent_step_m` (proposed `0.0010 m`/step = `0.10 m/s` @ `100 Hz`)
4. `max_below_rim_m` (proposed `0.0 m` — stop at rim altitude `z = 0.035 m`)
5. `max_descent_steps` (proposed `40` steps)
6. `contact_hold_steps` (proposed `5` steps = `50 ms` = `25` substeps @ `500 Hz`)
7. `retract_clearance_m` (proposed `0.008 m` above rim)
8. `descent_requires_fine_alignment` (proposed `false` so rim contact is reachable for wall-filter characterization)
