# HOROS PROBE-1 — Phase 2.3AC.12 Real Telemetry Contract & Qualification Integration

**Date:** 2026-12-30  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Starting HEAD:** `cfdf4fb78941b92051586f8296aed0ac39871822` (`Phase 2.3AC.11`)  
**Mode:** STRICTLY OFFLINE (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, zero Modal/GPU/Isaac Sim runs)

## 1. Files Inspected
- `Research-003/src/probe1_3d/franka_peginhole_controller_v2_1.py`
- `Research-003/src/probe1_3d/isaac_live_scene.py`
- `Research-003/src/probe1_world_model/phase21_episode_collector.py`
- `Research-003/src/probe1_world_model/phase23ac8_qualification_spec.py`
- `Research-003/src/probe1_world_model/phase23p_single_episode_collector.py`
- `Research-003/tests/test_phase23ac11_owner_approval_boundaries.py`
- `Research-003/reports/phase2_3/PHASE2_3AC11_OWNER_APPROVAL_BOUNDARY_AUDIT.md`

## 2. Telemetry Gaps Closed (Schema `probe1_p23p_single_episode_v1.1`)
1. **Controller altitude target preserved:** `IsaacLabFrankaBackend.step_control()` now calls `compute_safe_action()` directly on V2.1 (single invocation, preserving `compute_action()` untouched for V1/V2), recording `target_altitude_m`, `controller_state`, `altitude_hold_active`, `insertion_allowed`, `commanded_cartesian_delta_m`, `altitude_target_timestamp_ns`, `altitude_measurement_timestamp_ns`, and `post_step_altitude_error_m = abs(post_step_peg_tip_z - target_altitude_m)`.
2. **Continuous peg orientation:** `compute_peg_endpoints_w()` now emits `peg_root_quat_wxyz` (unit-normalized), `peg_axis_z_world`, and numerically clamped `peg_axis_error_rad` against desired downward axis `(0, 0, -1)` alongside `peg_pointing_down_in_world`. Zero-norm/invalid quaternions remain `None` (fail-closed).
3. **Simulation timestamps & `dt_s`:** Frames emit monotonic simulation `timestamp_ns`, adjacent-delta `dt_s` (baseline `0 ns` at episode reset), and separate `utc_timestamp`. `validate_timestamp_sequence()` rejects missing, duplicate, non-increasing, or mismatched intervals.
4. **500 Hz substep wall-contact forces:** `extract_filtered_peg_wall_contact_force()` now returns `per_filter_vectors_n`, `per_filter_norms_n`, `filter_names`, `coordinate_frame="world"`, and `units="N"`. `step_control()` samples filtered `force_matrix_w` after **every** physics substep into `substep_contact_forces`, keeping `controller_input_contact_force_n` distinct. No zero substitution and no `net_forces_w` fallback.
5. **Stability kinematics:** Emits `peg_tip_lateral_speed_m_s`, `peg_tip_axial_velocity_m_s`, `peg_angular_velocity_rad_s`, `radial_alignment_error_m`, and `insertion_depth_m` without inventing a 5-frame stability threshold.
6. **Production qualification call path:** `run_single_diagnostic_episode()` now invokes `evaluate_full_episode_qualification()` directly on actual collected frames and attaches `result["qualification_evaluation"]`, returning separate `data_integrity`, `safety_gate_assessment`, and `task_outcome` blocks. Diagnostic-only runs can never qualify as datasets.
7. **Stage vocabulary aligned:** `DEFAULT_STAGE_ALTITUDE_ERROR_LIMITS_M` now matches the actual V2.1 controller stages (`approach`, `alignment`, `contact`, `insertion`, `recovery`, `terminal`) — removed unrelated `hover` and `descent` keys.

## 3. Seven Owner-Approval Boundaries (All Still `REQUIRES_OWNER_APPROVAL`)
1. `min_required_insertion_depth_m` (proposed: `0.0175 m`)
2. `approved_min_stable_insertion_frames` (proposed: `5 frames`)
3. `max_allowed_contact_force_n` (proposed: `25.0 N`)
4. `approved_sustained_force_min_duration_s` (proposed: `0.02 s`)
5. `max_allowed_peak_contact_force_n` (proposed: `50.0 N`)
6. `max_allowed_force_impulse_ns` (no numeric proposal; `N·s` accumulated force-magnitude integral)
7. `max_allowed_altitude_error_m` or `approved_stage_altitude_error_limits_m`

## 4. Remaining Limitations & Blockers
- CPU mock integration validates schema, propagation, timestamps, vector-cancellation peak checks, and fail-closed semantics only — **not** live Isaac Sim 5.1.0 / L40S physics behavior.
- Live 400-step V2.1 episode (`p16_nominal_approach_v2_01`) remains blocked pending explicit owner approval of all 7 thresholds and live execution authorization.

## 5. Execution Restrictions Confirmation
- Zero Modal jobs launched, zero GPUs provisioned, zero Isaac Sim runs, zero live episodes collected, zero remote dataset writes, zero training, zero controller tuning changes, and zero owner thresholds approved.
