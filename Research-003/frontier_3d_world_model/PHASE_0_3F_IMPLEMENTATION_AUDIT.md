# HOROS PROBE-1 — Phase 0.3F Implementation Audit

**Branch:** `research/probe1-phase0-3f-live-runtime-qualification`
**Base `main` Commit:** `90e7324` (Phase 0.3E merged)
**Status:** `IMPLEMENTED_AND_CPU_TESTED_BLOCKED_BY_APPROVAL`

---

## 1. Audited Components

- `Research-003/src/probe1_3d/phase03f_qualification.py` (`PegGraspPrepSpec`, `Phase03FCheckResult`, `validate_franka_joint_motion`, `evaluate_phase03f_report`)
- `Research-003/scripts/run_phase03f_qualification.py` (approval-gated live entrypoint)
- `Research-003/src/probe1_3d/isaac_live_scene.py`, `modal_sim_infra.py`, `modal_sim_app.py`, `Dockerfile.isaaclab23`

## 2. Key Audit Findings

1. **Detached Peg vs. Physical Grasp:** `PegGraspPrepSpec` explicitly defines `finger_open_width_m=0.040` > `peg_diameter_m=0.020` > `finger_closed_width_m=0.019` and enforces `kinematic_init_is_physical_grasp=False` so kinematic spawn initialization is never conflated with a friction grasp.
2. **Franka Motion Verification:** `validate_franka_joint_motion` verifies `panda_joint1..7` ordering, finite tensors, and non-zero observed joint displacement (`>= 1e-4` rad) rather than trusting API call return status.
3. **Approval Gates Preserved:** All five independent gates (`nvidia_eula_accepted`, `approve_remote_image_build`, `approve_gpu_provisioning`, `approve_paid_job_execution`, `approve_remote_artifact_write`) remain fail-closed (`False` by default).
4. **Unverified Live Runtime:** Actual Isaac Sim 5.1.0 / Modal L40S Vulkan/RTX startup, physical gripper closure, RGB-D rendering, and ContactSensor output remain `BLOCKED_BY_APPROVAL`.
