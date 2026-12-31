# HOROS PROBE-1 — Phase 2.3AC.13 Live V2.1 Telemetry Characterization Readiness

**Date:** 2026-12-31  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Starting HEAD (inspected):** `1f24203` (advanced past `bb08e0d` via PR #200 merge `a3df603` and paper email fix `0402730`; all newer work preserved)  
**Mode:** STRICTLY OFFLINE (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`)

## 1. Repository & Provenance Verification
- **V2.1 controller:** `Research-003/src/probe1_3d/franka_peginhole_controller_v2_1.py`  
  SHA-256: `e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75`
- **Arm B manifest:** `Research-003/reports/phase2_3/phase23ac_arm_b_manifest.json`  
  SHA-256: `254766cdcff8668d02f0a45b3f34f7a7385fd7021702db6b5d768efd75907ca1` (verified exact match with `ARM_B_MANIFEST_SHA256`)
- **Pilot plan manifest:** `Research-003/reports/phase1_6/pilot_plan_manifest.json`  
  SHA-256: `fa219be2eeb8f8b1a5823e8f2e713f7ca2ce9074ee84af020c28e9147374c75a`
- **Other inspected module digests:**
  - `isaac_live_scene.py`: `769e5cf6a1c51fbb850c0a206263811b96d6ac0fdeefe1ea0798ea6209682e96`
  - `phase23p_single_episode_collector.py`: `0f55a6ed63952544bc7cf82a4a037d6c06bfa17547de8db80f53e0ed4511e93e`

## 2. Changes Made
1. **Restored V2.1 `compute_safe_action()` guard** in `Research-003/src/probe1_world_model/phase21_episode_collector.py`: reverted an accidental uncommitted removal of `self.controller_version == CONTROLLER_VERSION_V2_1` so V1/V2 continue using `compute_action()` strictly.
2. **Resolved impulse vs peak-force naming inconsistency** in `Research-003/src/probe1_world_model/phase23ac8_qualification_spec.py`:
   - Removed misnamed `proposed_max_allowed_contact_force_impulse_n: float = 50.0` and `proposed_impulse_ceiling_n`.
   - Added `proposed_max_allowed_peak_contact_force_n: float = 50.0` (unit `N`, heuristic 2.0× sustained proposal, explicitly distinct from impulse).
   - Added `proposed_max_allowed_force_impulse_ns: Optional[float] = None` (unit `N*s`, **no numeric proposal invented**; accumulated force-magnitude integral `sum(||F_i|| * dt_i)`).
   - Validated `proposed_max_allowed_force_impulse_ns > 0` when set.
   - All 7 owner-approval boundaries remain `None` / `REQUIRES_OWNER_APPROVAL`.
3. **Added declarative AC13 diagnostic config:** `Research-003/configs/phase23ac13_v21_telemetry_01.json`.
4. **Added AC13 readiness test suite:** `Research-003/tests/test_phase23ac13_telemetry_readiness.py`.

## 3. Telemetry Audit Results
Verified real `IsaacLabFrankaBackend.step_control()` and `run_single_diagnostic_episode()` paths:
1. **Controller provenance:** version, commit, source path, and implementation SHA-256 captured and validated.
2. **Peg position & orientation:** continuous `peg_root_quat_wxyz`, `peg_axis_z_world`, clamped `peg_axis_error_rad`, and `peg_pointing_down_in_world` (invalid/zero-norm quaternions remain `None`).
3. **Altitude tracking:** `target_altitude_m` propagated from `compute_safe_action()` (V2.1 only) with `post_step_altitude_error_m` computed post-substeps.
4. **Simulation timestamps & `dt_s`:** monotonic `timestamp_ns` from `self._sim_step_count * self.physics_dt_s * 1e9`, rejecting non-increasing timestamps.
5. **500 Hz substep contact forces:** `extract_filtered_peg_wall_contact_force()` runs after each of the 5 physics substeps using `force_matrix_w`, preserving `per_filter_vectors_n`, `per_filter_norms_n`, `filter_names`, `coordinate_frame="world"`, `units="N"`, and explicit `UNAVAILABLE` status on missing sensor data (no zero substitution, no `net_forces_w` fallback).
6. **Joint state, margins & torques:** `q_rad`, `dq_rad_s`, `q_target_rad`, `applied_torque_nm`, `computed_torque_nm`, and `FRANKA_PANDA_CFG` margins computed with zero invented tolerances.
7. **Stage transitions, scene integrity, aborts & shutdown:** all emitted cleanly and separated from qualification verdict.
8. **Diagnostic isolation:** `run_single_diagnostic_episode()` routes 200-step diagnostic frames into `evaluate_full_episode_qualification()` using the default 400-step `FullEpisodeQualificationSpec`, ensuring a 200-step diagnostic PASS can never qualify a dataset.

## 4. Live Execution Environment Readiness
- `Research-003/scripts/modal_sim_app.py` supports `--diagnostic-mode`, `--max-control-steps 200`, `--controller-version probe1_controller_v2_1`, and forbids `output_dir` / remote persistence when `diagnostic_mode=True`.
- Historical AC7 evidence remains strictly separate from AC13.
- Live Isaac Sim 5.1.0 / L40S CUDA/Vulkan runtime availability was **not** probed in this offline phase.

## 5. Diagnostic Configuration (`phase23ac13-v21-telemetry-01`)
- Config: `Research-003/configs/phase23ac13_v21_telemetry_01.json`
- Controller: `probe1_controller_v2_1`
- Steps: `200` control steps × `5` physics substeps = `1000` physics substeps (`100 Hz` control / `500 Hz` physics)
- Mode: `diagnostic_mode = true`, `retries = 0`
- Boundaries: `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`, `approve_remote_artifact_write=false`, `dataset_writes_enabled=false`, `promote_to_qualified_dataset=false`

## 6. Acceptance Criteria
1. Correct controller provenance (`probe1_controller_v2_1` + matching SHA-256).
2. Complete 200-control-step / 1000-substep execution.
3. Valid monotonic simulation timestamps and `dt_s`.
4. Actual 500 Hz substep contact-force sample coverage (`force_matrix_w`).
5. Valid continuous peg orientation measurements.
6. Valid target and post-step altitude measurements.
7. Correct joint-state and hardware limit margin telemetry.
8. No unexplained missing measurements or zero substitution.
9. Valid pre/post scene-integrity checks.
10. Correct shutdown classification.
11. Zero unauthorized persistence or dataset promotion.

## 7. Remaining Blockers & Authorization Status
- **Live execution NOT authorized:** `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`.
- **All 7 owner-approval thresholds remain `REQUIRES_OWNER_APPROVAL`** (none fabricated or approved).
- **No live GPU/Modal/Isaac Sim verification** of AC12/AC13 telemetry has occurred yet.
