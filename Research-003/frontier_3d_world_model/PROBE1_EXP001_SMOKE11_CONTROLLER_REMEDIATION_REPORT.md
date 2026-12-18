# PROBE-1 EXP-001 — Smoke-11 Controller Remediation Report

**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-exp001-smoke04-remediation`  
**Base Commit:** `a5e98e1`  
**Mode:** Offline remediation only (`$0.00` spent; no Modal/GPU/Pilot-03/training)

---

## 1. Root Cause from Smoke-11

In `phase043-modal-smoke-11` (`a5e98e1`), the peg tip descended along the outside of the HoleFixture (`y = -0.0710 m`, `radial_alignment_error_m = 0.071462 m`) to table level (`z = 0.0015 m`) and hit `high_contact_jam` (`33.05 N`).

Two controller flaws caused this:
1. **Time-gated descent:** `FrankaPegInHoleController.compute_safe_action()` used `frac = step_idx / (num_steps - 1)` and commanded `-Z` descent (`-0.005 m/step`) in `approach` and `alignment` regardless of XY misalignment.
2. **Peg-center alignment & loose tolerances:** `compute_safe_action()` measured `radial_err` from peg center `obj_pos_m` rather than `peg_tip_pos_m`, and both insertion mode (`2.5 mm`) and `evaluate_episode_outcome()` (`max(clearance * 1.5, 2.0 mm)`) used tolerances far looser than the `0.45 mm` physical radial clearance (`hole_radius=0.01045 m - peg_radius=0.01000 m`).

---

## 2. Geometry-Gated State Machine & Peg-Tip Integration

- **Peg-Tip Input (`wxyz`):** `IsaacLabEpisodeBackend.run_episode()` computes `peg_tip_pos_m = compute_peg_tip_pos_w(obj_pos, obj_quat, peg_length_m=scene_spec.peg.length_m)` and passes it explicitly to `compute_safe_action()`. Missing or non-finite `peg_tip_pos_m` fails closed (`rejected=True`, `controller_state="FAIL_CLOSED"`) with no fallback to peg center.
- **Physical Clearance & Tolerances:**
  - `available_radial_clearance_m = max(0.0, hole_radius_m - peg_radius_m)` (`0.00045 m` = `0.45 mm`)
  - `coarse_alignment_threshold_m = 0.004 m` (`4.0 mm`)
  - `hover_clearance_m = 0.008 m` (`8.0 mm` above `hole_mouth_z = 0.035 m`, i.e. `z = 0.043 m`)
  - `fine_alignment_threshold_m = 0.65 * available_radial_clearance_m` (`0.0002925 m` ≈ `0.29 mm`)
- **State Machine:**
  - **State A (`XY_APPROACH`):** `radial_err > coarse_threshold` -> horizontal XY correction only, `dz = 0.0`, `insertion_allowed = False`.
  - **State B (`SAFE_HOVER`):** `radial_err <= coarse_threshold` and above hover -> controlled descent to `hover_z = 0.043 m` only.
  - **State C (`FINE_ALIGNMENT`):** At hover (`z ≈ 0.043 m`), `coarse_aligned` but `radial_err > fine_threshold` -> hold Z (`dz = 0.0`), refine XY.
  - **State D (`INSERTION`):** `radial_err <= fine_threshold`, `contact_sensor_valid=True`, at/below hover, and no excessive force -> `descent_gate_active = False`, `insertion_allowed = True`, controlled `-Z` descent.
  - **State E (`CONTACT_MISALIGNED` / `RETRACT_MISALIGNED` / `RECOVERY`):** Wall contact outside `fine_threshold` blocks descent (`dz >= 0.0`); misaligned peg below hole entrance retracts upward (`dz = +0.005 m`); `force_norm > 25.0 N` triggers 3-step `RECOVERY` (`dz = +0.006 m`).
- **Outcome Evaluation:** `evaluate_episode_outcome()` now requires `radial_err <= max(clearance_m, 1e-4)` (`0.45 mm`) at the peg tip and `inserted_depth >= 0.4 * hole_depth_m`.
- **Auditable Telemetry:** `ControllerStepResult` and `collection_manifest.json` (`geometry_summary`) record `peg_tip_pos_m`, `radial_alignment_error_m`, `coarse_alignment_threshold_m`, `fine_alignment_threshold_m`, `available_radial_clearance_m`, `descent_gate_active`, `descent_gate_reason`, `controller_state`, `commanded_cartesian_delta_m`, and `insertion_allowed`.

---

## 3. Verification & Next Recommendation

- **Regression Suite:** `Research-003/tests/test_smoke11_controller_remediation.py` adds all 10 mandatory controller/geometry tests; full suite `python -m pytest Research-003/tests -q` passed (`310 passed, 3 skipped`).
- **Frozen GRU Config:** Unchanged (`Probe1ModelConfig().config_sha256() == "b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468"`).
- **Remaining Limitations:** Sim-to-real joint compliance / IK lag during live contact may still require tuning `coarse_alignment_threshold_m` or `hover_clearance_m` after observing live telemetry.
- **Next Recommendation:** Authorize **one** single-episode 250-step live diagnostic (`phase043-modal-smoke-12`) to verify `XY_APPROACH -> SAFE_HOVER -> FINE_ALIGNMENT -> INSERTION` in Isaac Sim before launching `Pilot-03`.

---

## 4. Final Offline Safety-Gate Audit (Pre-Smoke-12)

- **Removed Hover-Plane Bypass:** Removed `or in_contact` from the `INSERTION` gate in `FrankaPegInHoleController.compute_safe_action()`; insertion now strictly requires `fine_aligned and sensor_valid and at_or_below_hover` (contact above the hover plane can never bypass hover gating).
- **Internal Contact Sensor Validation:** `compute_safe_action()` no longer trusts `contact_sensor_valid` alone—it validates internally that `contact_force_n` is non-`None`, has shape `(3,)`, and contains only finite values before marking `sensor_valid = True` or authorizing insertion.
- **Synthetic Rollout Clarification:** `test_10_deterministic_250_step_sequence_aligns_before_descent` in `test_smoke11_controller_remediation.py` is explicitly documented as a deterministic synthetic controller rollout (advancing peg tip via commanded Cartesian deltas), not a live Isaac Sim physics simulation.
- **Regression Verification:** Added `test_08b_fine_alignment_above_hover_with_contact_blocks_insertion` and explicit `contact_force_n=None` / `NaN` / malformed-shape assertions; full suite `python -m pytest Research-003/tests -q` passed (`311 passed, 3 skipped`).
