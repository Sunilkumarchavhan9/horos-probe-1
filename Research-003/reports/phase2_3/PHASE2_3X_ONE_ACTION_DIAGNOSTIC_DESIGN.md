# HOROS PROBE-1 — Phase 2.3X Design: One-Action Repaired-Scene Controller Smoke Test

**Date:** 2026-12-28  
**Status:** DESIGN ONLY (NOT IMPLEMENTED / NOT EXECUTED — awaiting owner approval)  
**Authorization:** `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `approve_remote_artifact_write=False`

## 1. Purpose
Verify **one single closed-loop `compute_action()` step** of the pinned Smoke-25 controller (`e6fe623991d75dbd87630bd0a3560fccd5a14315`) on the newly repaired, live-verified Phase 2.3W scene before launching the next 400-step episode (`p16_nominal_approach_01`).

## 2. Proposed Job Specification
- **Job kind (dedicated):** `phase23x_one_action_repaired_smoke_test`
- **Target hardware:** 1× Modal `NVIDIA L40S`, 32 GiB RAM, `300s` deadline (`240s` subprocess + `60s` reserve), `0` retries.
- **Persistence:** inline-only (`approve_remote_artifact_write=False`), zero volume writes/commits, zero episode IDs, zero dataset generation, zero training.

## 3. Exact Execution Sequence
1. Initialize Isaac Sim 5.1.0 / Isaac Lab 2.3.2 & Franka scene (`IsaacLabFrankaBackend.start()`).
2. Create/reuse `/World/envs/env_0/PegHandFixedJoint` via `attach_peg_to_hand_usd()`.
3. Reset simulation and apply `probe1_initial_state_contract_v1.0` (`EXPLICIT_HOME_ZERO_VEL`).
4. Run `validate_scene_integrity()` pre-action (fail closed if any of the 6 flags is `False`).
5. Capture pre-action state: `q_rad`, `dq_rad_s`, `hand_pose_w`, `peg_root_pose_w`, `peg_tip_pose_w`, `hole_mouth_xyz_m`, `contact_force_n` (with availability mask).
6. Invoke pinned `FrankaPegInHoleController.compute_action()` **exactly once**.
7. Validate returned 7-DoF target (finite, within `FRANKA_JOINT_LOWER_RAD` / `FRANKA_JOINT_UPPER_RAD`).
8. Apply target and execute **exactly 5 physics substeps** @ 500 Hz.
9. Capture post-action state: `q_rad`, `dq_rad_s`, `applied_torque_nm`, `computed_torque_nm`, `contact_force_n`, `wrench_6d: null` (`UNAVAILABLE`), `hand_pose_w`, `peg_root_pose_w`, `peg_tip_pose_w`.
10. Re-run `validate_scene_integrity()` post-action to confirm attachment drift `≤ 0.002 m` / `0.02 rad`, hole discrepancy `≤ 1e-6 m`, and peg-tip pointing downward aligned with `panda_hand`.
11. Emit unique structured inline JSON report; bounded forced-exit reporting kept honest (`FORCED_EXIT`, `CLEAN_SHUTDOWN_VERIFIED=false`).

## 4. Fail-Closed Conditions
- Controller rejection or exception.
- Non-7, non-finite, or out-of-limit action target.
- Velocity/effort/position limit violations.
- Any post-action scene-integrity flag `False` (attachment drift, hole mismatch, tip sign flip).
- `controller_invocation_count != 1` or `physics_substeps_executed != 5`.

## 5. Remaining Risks
- Modal gVisor `SimulationApp.close()` timeout (`FORCED_EXIT`) remains expected.
- Cold image rebuild risk (`~$0.25` / ~1500s) if Docker layers miss cache; warm runtime max est. `$0.1951` (300s).
- `wrench_6d` remains `UNAVAILABLE` (not attached in current scene).
