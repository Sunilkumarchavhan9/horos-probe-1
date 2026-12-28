# HOROS PROBE-1 — Phase 2.3S Deterministic Initial-State Integration

**Date:** 2026-12-28  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Contract Version:** `probe1_initial_state_contract_v1.0`  
**Approved Strategy:** `EXPLICIT_HOME_ZERO_VEL` (Strategy B)  
**Canonical Pilot Manifest:** unchanged (`plan_sha256`: `e373f4563b6936aa43a06b0c7f081197455686d6a9512e6506d421ffea74f3d1`)

## Canonical Initial State
- **Arm joints (`panda_joint1..7`):** `[0.0, -0.569, 0.0, -2.810, 0.0, 2.241, 0.785]` rad (`FRANKA_HOME_Q_RAD`)
- **Finger joints (`panda_finger_joint1..2`):** `[0.04, 0.04]` m
- **All 9 joint velocities:** `[0.0] * 9`

## Reset Lifecycle Ordering
1. `sim_ctx.reset()`
2. Verify articulation initialized & resolve arm/finger joint indices by name (never assume 0–6).
3. Build `(1, 9)` position and zero-velocity arrays; convert lazily to PyTorch tensors matching `franka.data.joint_pos.device` / `dtype` and `franka.data.joint_vel.dtype`.
4. Call `franka.write_joint_state_to_sim(q_tensor, dq_tensor)`.
5. Read back `joint_pos` and `joint_vel`; verify all 9 joints against limits and the approved contract (`readback_atol = 1e-6`, float32 representation tolerance).
6. Call `controller.reset(seed=...)` only after readback validation succeeds.
7. Permit first `compute_action()` only after validated reset.

## Isolated Diagnostic Job
- Job kind: `phase23_initial_state_smoke_test`
- Entry point: `Research-003/src/probe1_world_model/phase23s_initial_state_smoke_test.py`
- Executes **zero** controller actions, **zero** physics substeps, **zero** episode IDs, **zero** volume commits, and **zero** training.

## Difference from Historical Runs
Historical Smoke-22/24/26 and Phase 2.3O runs relied on `sim_ctx.reset()` without `write_joint_state_to_sim()`, leaving `panda_joint4` outside its upper limit (`-0.0106 > -0.0698 rad`) and `panda_joint5` at `-3.2417 rad/s`. `probe1_initial_state_contract_v1.0` fixes this explicitly and is versioned separately from the unchanged pilot manifest.
