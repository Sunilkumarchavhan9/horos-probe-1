# HOROS PROBE-1 — Phase 2.3AC.10 Integrated Qualification & Safety Gate

**Date:** 2026-12-29 | **Mode:** OFFLINE ONLY (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`)
**Base HEAD:** `31b29d72ad8575df2f102568b1dc6e80894ccc8c`

## 1. Previous Integration Gap
In Phase 2.3AC.9, `check_insertion_depth()`, `check_contact_force()`, and `check_altitude_error()` were added as standalone helpers, but `evaluate_full_episode_qualification()` never invoked them against recorded telemetry frames.

## 2. Files Changed
- [`Research-003/src/probe1_world_model/phase23ac8_qualification_spec.py`](../src/probe1_world_model/phase23ac8_qualification_spec.py)
- [`Research-003/tests/test_phase23ac10_integrated_qualification_gate.py`](../tests/test_phase23ac10_integrated_qualification_gate.py)
- [`Research-003/frontier_3d_world_model/PHASE2_3AC10_INTEGRATED_QUALIFICATION_SAFETY_GATE.md`](PHASE2_3AC10_INTEGRATED_QUALIFICATION_SAFETY_GATE.md)

## 3. Telemetry-to-Evaluator Data Flow
`report["telemetry_frames"]` (or explicit `telemetry_frames=`) → `validate_qualification_thresholds(spec)` → episode-level hard checks (`controller_provenance`, `training_disabled`, `episode_steps_complete`, `scene_integrity_pre_and_post`, `no_abort_snapshot`, `shutdown_honestly_classified`) → integrated per-frame safety gates (`insertion_depth_gate`, `contact_force_peak_gate`, `contact_force_sustained_gate`, `contact_force_impulse_gate`, `altitude_error_gate`) → combined fail-closed verdict (`QUALIFIED` | `PENDING_OWNER_THRESHOLDS` | `BLOCKED_INVALID_THRESHOLD` | `BLOCKED_MISSING_TELEMETRY` | `FAIL`).

## 4. Integrated Safety Gates & Formulas
1. **Threshold validation (`validate_qualification_thresholds`):** Rejects NaN/inf, non-positive limits, `peak < sustained`, `min_required_insertion_depth_m > hole_depth_m`, `hole_radius_m <= peg_radius_m`, and `min_stable_insertion_frames < 1`.
2. **Insertion-depth gate (`_eval_insertion_depth_gate`):** `depth_m = hole_mouth_z_m - peg_tip_z_m`, `radial_err_m = hypot(hr_x, hr_y) <= hole_clearance_m (0.00045 m)`, `peg_pointing_down_in_world != False`, floor over-penetration fails closed, and requires `min_stable_insertion_frames` consecutive valid frames.
3. **Contact-force peak gate (`_eval_contact_force_gates`):** `max_i ||F_i|| <= peak_limit_n` (`N`).
4. **Contact-force sustained gate:** Contiguous duration `sum(dt_i)` where `||F_i|| > sustained_limit_n` must stay `< sustained_force_min_duration_s` (`0.02 s`). Single isolated spike does **not** trigger sustained violation.
5. **Contact-force impulse gate:** `J = sum(||F_i|| * dt_i)` (`N·s`). Never conflates `50 N` peak with `N·s` impulse; remains `REQUIRES_OWNER_APPROVAL` until an `N·s` threshold is explicitly set.
6. **Stage-aware altitude-error gate (`_eval_stage_aware_altitude_gate`):** `|peg_tip_z_m - target_altitude_m| <= stage_limit_m` using explicit stage map (`approach: 0.050`, `hover: 0.025`, `alignment: 0.020`, `descent: 0.020`, `contact: 0.015`, `insertion: 0.015`, `recovery: 0.050`, `terminal: 0.050`). Missing `task_stage` or `target_altitude_m` returns `BLOCKED_MISSING_TELEMETRY`.

## 5. Status & Approval Boundaries
- **Implemented & unit/integration tested (synthetic CPU fixtures):** All gates above.
- **Proposed, NOT owner-approved:** `min_required_insertion_depth_m = 0.0175 m`, `max_allowed_contact_force_n = 25.0 N`, `max_allowed_peak_contact_force_n = 50.0 N`, `max_allowed_altitude_error_m = 0.050 m`, and `max_allowed_force_impulse_ns` (no numeric proposal yet).
- **Blocked by missing live telemetry:** Per-frame live V2.1 force/torque/stage traces (not present in `phase23ac6-v21-diag-01` inline summary).
- **Not yet validated live:** Full 400-step V2.1 manipulation episode (`p16_nominal_approach_v2_01`).
