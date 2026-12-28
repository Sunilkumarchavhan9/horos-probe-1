# HOROS PROBE-1 — Phase 2.3W Scene-Integrity Repair

**Date:** 2026-12-28  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Mode:** Preparation & local validation only (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `approve_remote_artifact_write=False`)

## 1. Original First Episode Protection
- Episode: `p16_nominal_approach_00` (preserved untouched, never reused, never overwritten).
- Raw SHA-256: `51effc2734ec93eb7877f8d612ad9f4c44bd47a4f2905e6119b2b343ad575e53`
- Canonical `payload_sha256`: `29d42f5f1967192addde37e423d92bbfba5206b232a4b4dd034998fed12b1776`
- Classification: **`INVALID_TASK_SCENE_CONFIGURATION`** — retained for simulator debugging and environment analysis, **excluded** from successful peg-manipulation datasets.
- Next unused `nominal_approach` episode ID in `pilot_plan_manifest.json`: **`p16_nominal_approach_01`** (`cfg_nominal_approach_01_m350_mu45`, `peg_mass_kg=0.35`, `static_friction=0.45`, `dynamic_friction=0.38`, `hole_offset_xy_m=[-0.0074, -0.01173]`, `seed=3402027`).

## 2. Three Confirmed Defects & Repairs

### H2 — Unattached Peg (`PRIMARY`)
- **Before:** `IsaacLabFrankaBackend._build_default_runtime_objects()` never called `attach_peg_to_hand_usd()`. The peg spawned as a free dynamic rigid body and fell under gravity at `-9.8100 m/s²`.
- **Repair:**
  - Made `attach_peg_to_hand_usd()` in `isaac_live_scene.py` **idempotent** (reuses/updates existing `UsdPhysics.FixedJoint` instead of duplicating joints).
  - Wired `attach_peg_to_hand_usd()` directly into `IsaacLabFrankaBackend._build_default_runtime_objects()` right after `InteractiveScene(scene_cfg)` (matching legacy `trajectory_collector.py`).
  - Added `_sync_peg_pose_to_hand()` in `IsaacLabFrankaBackend.reset_episode()` to align the peg root pose to `panda_hand + offset` after `sim_ctx.reset()` and `apply_deterministic_initial_state()`, then verify `verify_peg_hand_attachment()` — **failing closed** if drift exceeds `max_pos_drift_m=0.002 m` or `max_rot_drift_rad=0.02 rad`.

### H3 — Hole Geometry Mismatch (`14.841 mm`, `SECONDARY`)
- **Before:** `start()` spawned the physical USD `HoleFixture` at default `(0.500, 0.000)`, while `step_control()` added `hole_offset_xy_m` (`[-0.00359, 0.0144]`), sending `(0.49641, 0.01440)` to the controller.
- **Repair:**
  - Added `resolve_hole_geometry(spec)` in `isaac_live_scene.py` as the **single source of truth** for the physical USD `HoleFixture`, controller `hole_center_xyz`, `hole_relative_position_m` telemetry, and validator.
  - Updated `IsaacLabFrankaBackend.start()` and `step_control()` to read from `self._resolved_hole_geometry["hole_mouth_xyz_m"]` instead of adding `self._episode_hole_offset_xy` separately.
  - Added `HOLE_GEOMETRY_CONSISTENT` check (`tol = 1e-6 m`) in `validate_scene_integrity()`.

### H1 — Peg-Tip Endpoint Orientation (`SECONDARY`)
- **Verified mathematically at `FRANKA_HOME_Q_RAD`:**
  - `T_link8` local `+Z` in world frame is `[0.0, 0.0, -1.0]` (pointing **down** toward the table).
  - `p_link8 = [0.3394, 0.0, 0.3628]`; `p_peg_root (+0.1334 Z) = [0.3394, 0.0, 0.2294]`; `p_peg_tip (+0.1634 Z) = [0.3394, 0.0, 0.1994]` (**bottom insertion tip**).
  - Therefore `+0.5 * peg_length_m` along peg local `+Z` **is correct** when the peg is rigidly attached to `panda_hand` with `offset_quat_wxyz = (1, 0, 0, 0)`. It only reported the top face in `p16_nominal_approach_00` because the peg was unattached with world-identity orientation (`local +Z` pointing **up**).
- **Repair:** Added `compute_peg_endpoints_w(peg_pos_w, peg_quat_wxyz, peg_length_m, hand_quat_wxyz=...)` returning both endpoints (`local_pos_z_endpoint_w`, `local_neg_z_endpoint_w`), `peg_local_z_w`, `pointing_down_in_world`, and `aligned_with_hand_z`. `validate_scene_integrity()` fails closed if peg local `+Z` does not align with `panda_hand` local `+Z` or does not point downward in world frame.

## 3. Unified Scene-Integrity Validator & Smoke Test
- Validator: `Research-003/src/probe1_world_model/phase23w_scene_integrity.py`
  - Verifies: `FRANKA_SCENE_READY`, `PEG_HAND_ATTACHMENT_VERIFIED`, `HOLE_GEOMETRY_CONSISTENT`, `PEG_TIP_GEOMETRY_VERIFIED`, `INITIAL_STATE_CONTRACT_VERIFIED`, `SCENE_INTEGRITY_VERIFIED`.
- Dedicated smoke test & Modal job kind: **`phase23w_scene_integrity_smoke_test`** (`phase23w_scene_integrity_smoke_test.py`)
  - Runs approved `probe1_initial_state_contract_v1.0`, verifies attachment + hole geometry + peg-tip endpoint, steps **5 neutral physics substeps**, re-verifies attachment intact.
  - Zero controller invocations, no episode ID, no dataset, no remote persistence, no training.
  - Wired through `modal_sim_infra.py` and `modal_sim_app.py` with `classify_phase23w_scene_integrity_result()`.

## 4. Experiment Versioning & Preserved Assets
- Smoke-25 controller (`e6fe623991d75dbd87630bd0a3560fccd5a14315`): **unchanged**.
- `probe1_initial_state_contract_v1.0`: **unchanged**.
- `pilot_plan_manifest.json`: **unchanged**.
- Actuator limits: **unchanged**.
- These three fixes are **implementation repairs** restoring the intended canonical scene behavior (no silent protocol change).

## 5. Remaining Uncertainty (Requires Live Verification)
- CPU mocks verify software wiring and math only; live USD `FixedJoint` creation, PhysX stability across 5 neutral substeps, and actual `panda_hand` pose readback require owner-approved execution of `phase23w_scene_integrity_smoke_test` on Modal L40S.
