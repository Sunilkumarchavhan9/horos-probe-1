# HOROS PROBE-1 — Phase 2.3AC.11 Owner-Approval Boundary Audit

**Date:** 2026-12-30  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Base HEAD:** `3f4750d4d80a2e62886bf7cb4773d9d57847e9cc` (`Phase 2.3AC.10: integrate qualification safety gates`)  
**Mode:** STRICTLY OFFLINE (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, zero Modal/GPU/Isaac Sim jobs launched)

## 1. Repository State & Untracked Files
- **Branch:** `research/probe1-p23-live-isaac-qualification`
- **Starting HEAD:** `3f4750d4d80a2e62886bf7cb4773d9d57847e9cc`
- **Pre-existing untracked paths preserved untouched:** `.venv-torch/`, `Research-003/experiments/`

## 2. Complete Threshold Inventory

| Parameter | Value & Units | Source Location | Classification / Provenance | Affects Verdict? | Approval Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `peg_radius_m` | `0.010 m` | `franka_peginhole_controller.py:322`, `phase23ac8_qualification_spec.py:45` | Nominal geometry | Yes (validation) | Geometry constant |
| `hole_radius_m` | `0.01045 m` | `franka_peginhole_controller.py:323`, `phase23ac8_qualification_spec.py:46` | Nominal geometry | Yes (validation) | Geometry constant |
| `hole_clearance_m` | `0.00045 m` | Derived `hole_radius_m - peg_radius_m` (`0.01045 - 0.010`) | Geometry-derived | Yes (`insertion_depth_gate`) | Geometry-derived |
| `hole_mouth_z_m` | `0.035 m` | `phase23ac8_qualification_spec.py:43` | Scene fixture geometry | Yes (`insertion_depth_gate`) | Geometry constant |
| `hole_depth_m` | `0.035 m` | `phase23ac8_qualification_spec.py:44` | Scene fixture geometry | Yes (`insertion_depth_gate`) | Geometry constant |
| `min_required_insertion_depth_m` | Default `None` (proposed `0.0175 m`) | `phase23ac8_qualification_spec.py:55,64` | Proposal (`0.5 * hole_depth_m`) | Yes (`insertion_depth_gate`) | `REQUIRES_OWNER_APPROVAL` |
| `approved_min_stable_insertion_frames` | Default `None` (proposal `min_stable_insertion_frames = 5 frames`) | `phase23ac8_qualification_spec.py:51,56` | Engineering proposal (not canonical) | Yes (`insertion_depth_gate`) | `REQUIRES_OWNER_APPROVAL` |
| `peg_pointing_down_in_world` | `bool` required (was defaulting to `True`) | `_eval_insertion_depth_gate` | Per-frame orientation telemetry | Yes (`insertion_depth_gate`) | Mandatory telemetry (`BLOCKED_MISSING_TELEMETRY` if absent/non-bool) |
| `max_allowed_contact_force_n` | Default `None` (proposed `25.0 N`) | `franka_peginhole_controller_v2_1.py:87` (`excessive_force_threshold_n`), `phase23ac8_qualification_spec.py:57,65` | Existing controller abort threshold reused as proposal | Yes (`contact_force_sustained_gate`) | `REQUIRES_OWNER_APPROVAL` |
| `approved_sustained_force_min_duration_s` | Default `None` (proposal `sustained_force_min_duration_s = 0.02 s`) | `phase23ac8_qualification_spec.py:52,58` | Engineering proposal (2 control ticks at 100 Hz; not backed by sensor spec) | Yes (`contact_force_sustained_gate`) | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_peak_contact_force_n` | Default `None` (proposed `50.0 N` via `proposed_max_allowed_contact_force_impulse_n`) | `phase23ac8_qualification_spec.py:59,66` | Proposal (`2 * 25.0 N` heuristic; distinct from impulse) | Yes (`contact_force_peak_gate`) | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_force_impulse_ns` | Default `None` (no numeric proposal) | `phase23ac8_qualification_spec.py:60` | Unspecified | Yes (`contact_force_impulse_gate`) | `REQUIRES_OWNER_APPROVAL` |
| `dt_s` | Per-frame explicit float (`> 0`); no silent fallback to `control_dt_s = 0.01 s` | `_eval_contact_force_gates` | Telemetry timestamp delta | Yes (`sustained`, `impulse`) | Mandatory telemetry (`BLOCKED_MISSING_TELEMETRY` if absent/invalid) |
| `max_allowed_altitude_error_m` | Default `None` (proposed `0.050 m`) | `franka_peginhole_controller_v2_1.py:97` (`altitude_error_abort_m`), `phase23ac8_qualification_spec.py:61,67` | Existing controller abort threshold reused as proposal | Yes (`altitude_error_gate`) | `REQUIRES_OWNER_APPROVAL` |
| `approved_stage_altitude_error_limits_m` | Default `None` (unapproved table: `approach: 0.050`, `hover: 0.025`, `alignment: 0.020`, `descent: 0.020`, `contact: 0.015`, `insertion: 0.015`, `recovery: 0.050`, `terminal: 0.050` m) | `DEFAULT_STAGE_ALTITUDE_ERROR_LIMITS_M` (`phase23ac8_qualification_spec.py:302`) | Unapproved AC.10 proposal table (not derived from approved spec) | Yes (`altitude_error_gate`) | `REQUIRES_OWNER_APPROVAL` |
| `max_radial_divergence_m` | `0.10 m` | `phase23ac8_qualification_spec.py:47` | Informational/spec field | No (not enforced in evaluator) | Informational |
| `joint_limit_soft_margin_rad` | `0.15 rad` | `phase23ac8_qualification_spec.py:48` | Informational/spec field | No (controller-side) | Informational |
| `max_allowed_recovery_cycles` | `5` | `phase23ac8_qualification_spec.py:68` | Informational/spec field | No (controller-side) | Informational |
| `training_permitted` | `0` | `phase23ac8_qualification_spec.py:69` | Hard safety invariant | Yes (`training_disabled`) | Enforced (`0`) |

## 3. Approval Bypasses Discovered in Phase 2.3AC.10
1. **Incomplete `owner_approval_pending_thresholds()`**: Only checked 3 fields (`min_required_insertion_depth_m`, `max_allowed_contact_force_n`, `max_allowed_altitude_error_m`). Omitted `max_allowed_peak_contact_force_n` (`50.0 N`), `max_allowed_force_impulse_ns`, `sustained_force_min_duration_s` (`0.02 s`), and `min_stable_insertion_frames` (`5`). Setting only those 3 allowed `verdict = "QUALIFIED"` with unapproved peak/impulse/duration/stability thresholds.
2. **Unapproved fallbacks returned `PASS`**:
   - `_eval_insertion_depth_gate` fell back to `0.0175 m` and `5 frames` and could return `PASS`.
   - `_eval_contact_force_gates` fell back to `25.0 N`, `50.0 N`, and `0.02 s` and could return `PASS`.
   - `_eval_stage_aware_altitude_gate` fell back to `DEFAULT_STAGE_ALTITUDE_ERROR_LIMITS_M` (`0.050–0.015 m`) and could return `PASS`.
3. **Missing orientation defaulted to `True`**: `f.get("peg_pointing_down_in_world", True) is not False` silently passed frames missing orientation telemetry.
4. **Missing `dt_s` defaulted to `spec.control_dt_s` (`0.01 s`)**: Assumed a fixed 100 Hz sampling interval without telemetry timestamp evidence.
5. **Overall verdict ignored `REQUIRES_OWNER_APPROVAL` gate statuses**: Final verdict logic only checked `failures`, `blocked_reasons`, and the incomplete 3-item `pending` list.

## 4. Impulse Metric Documentation
The implemented metric in `contact_force_impulse_gate` is:
- **Formula:** `sum(||F_i|| * dt_i)`
- **Units:** `N·s`
- **Definition:** **Accumulated force-magnitude integral** (`accumulated_force_magnitude_integral: sum(||F_i|| * dt_i)`). This is distinct from net vector impulse (`||sum(F_i * dt_i)||`) and distinct from the `50.0 N` peak force proposal.
- **Timestamp requirement:** Every frame must carry an explicit finite positive `dt_s`. Missing or invalid `dt_s` returns `BLOCKED_MISSING_TELEMETRY`.

## 5. Code Changes Applied
- **`Research-003/src/probe1_world_model/phase23ac8_qualification_spec.py`**:
  - Added explicit unapproved (`None`) fields: `approved_min_stable_insertion_frames`, `approved_sustained_force_min_duration_s`, `approved_stage_altitude_error_limits_m`.
  - Updated `owner_approval_pending_thresholds()` to report every unapproved qualification threshold.
  - Updated `validate_qualification_thresholds()` to validate the new optional approved fields.
  - Updated `_eval_insertion_depth_gate`, `_eval_contact_force_gates`, and `_eval_stage_aware_altitude_gate` so unapproved thresholds strictly return `REQUIRES_OWNER_APPROVAL` (never `PASS`).
  - Required explicit boolean `peg_pointing_down_in_world` and explicit positive `dt_s` (no silent defaults).
  - Explicitly tagged `contact_force_impulse_gate` with `metric_definition = "accumulated_force_magnitude_integral: sum(||F_i|| * dt_i)"`.
  - Updated `evaluate_full_episode_qualification()` so `QUALIFIED` is reachable **only** when `failures == []`, `blocked_reasons == []`, `owner_approval_pending == []`, and every single gate returns `PASS`.
- **`Research-003/tests/test_phase23ac10_integrated_qualification_gate.py`**: Updated synthetic `_approved_spec()` helper and `test_12` assertions to match strict approval semantics.
- **`Research-003/tests/test_phase23ac11_owner_approval_boundaries.py`**: Added dedicated integration tests covering every audit requirement.

## 6. Remaining Owner Decisions (All Still `REQUIRES_OWNER_APPROVAL`)
No threshold was approved on behalf of the owner. Before any episode can receive `QUALIFIED`, the research owner must explicitly approve:
1. `min_required_insertion_depth_m` (proposed: `0.0175 m`)
2. `approved_min_stable_insertion_frames` (proposed: `5 frames`)
3. `max_allowed_contact_force_n` (proposed: `25.0 N`)
4. `approved_sustained_force_min_duration_s` (proposed: `0.02 s`)
5. `max_allowed_peak_contact_force_n` (proposed: `50.0 N`)
6. `max_allowed_force_impulse_ns` (no numeric proposal yet; `N·s` accumulated force-magnitude integral)
7. Either `max_allowed_altitude_error_m` (proposed: `0.050 m`) or an explicit `approved_stage_altitude_error_limits_m` dict covering every executed stage.

## 7. Execution Restrictions Confirmation
- No Modal jobs launched.
- No GPUs provisioned.
- No Isaac Sim execution.
- No episodes collected or remote datasets written.
- No training launched.
- No controller behavior or historical datasets modified.
- No owner threshold approved.
