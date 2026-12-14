# HOROS PROBE-1 — Phase 0.3D Implementation Plan

**Objective:** Close all physical, sensing, and reproducibility gaps identified in `PHASE_0_3D_IMPLEMENTATION_AUDIT.md` in priority order.

---

## Milestone 1 — Live Runtime Qualification (Approval-Gated)
- **Task 1.1:** Operator installs `modal` CLI and authenticates (`modal token new`).
- **Task 1.2:** With explicit human approval, build `Dockerfile.isaaclab23` on Modal and execute `modal_sim_app.py --execute` smoke test on `L40S`.
- **Task 1.3:** Verify Vulkan/RTX headless RGB-D rendering (`wrist_rgbd`, `workspace_rgbd`) and adjust `workspace_rgbd` pitch/offset if the hole is outside FOV.
- **Dependencies:** Explicit human approval + NVIDIA EULA acceptance.
- **Test Requirement:** Live `phase03b_smoke_test_report.json` with `headless_rgbd_verified == True`.

## Milestone 2 — Physical Coupling & Contact Verification
- **Task 2.1:** Add deterministic `seed` propagation to `LivePegInHoleSceneSpec` and `SimulationCfg`.
- **Task 2.2:** Attach/grasp peg with Franka `panda_hand` / `panda_link8` (or calibrated initial grasp) and add closed-loop `set_joint_position_target()` / `ee_delta_pose` controller stepping.
- **Task 2.3:** Add a controlled contact-activation check reading `force_matrix_w` (`peg` vs `hole_wall_*`) to verify non-zero contact forces during wall contact and zero forces when separated.
- **Dependencies:** Milestone 1 live runtime qualification.
- **Test Requirement:** Live contact activation/deactivation test + CPU spec/schema tests.

## Milestone 3 — Missing Sensor Integration (`wrench_6d`, `tactile_sensor`)
- **Task 3.1:** Wire 6-axis wrist force/torque readout (`panda_link8` frame, `[N, N, N, N*m, N*m, N*m]`, `100 Hz` / `20 Hz`) and remove `NOT_IMPLEMENTED` only after live validation.
- **Task 3.2:** Evaluate TacSL / per-taxel tactile plugin compatibility with Isaac Sim 5.1.0 / Isaac Lab v2.3.2 (`(64, 3)` N in `sensor_local_N`).
- **Dependencies:** Milestone 2 physical coupling.
- **Test Requirement:** Tensor shape, unit, frame, and finiteness validation tests.

## Milestone 4 — Two-Stage Deterministic Trajectory Collection
- **Task 4.1:** Implement Pass 1 state snapshot/restoration and Pass 2 RGB-D replay alignment in `two_stage_runner.py`, replacing `NotImplementedError` only after deterministic replay is verified.
- **Task 4.2:** Integrate `trajectory_schema.py` (`TrajectoryRecord`) with `data_storage.py` HDF5 writer and `dataset_schema.py` grouped split firewall.
- **Dependencies:** Milestones 1–3.
- **Test Requirement:** Deterministic replay equivalence test (`Pass 1` vs `Pass 2` joint/peg states within tolerance) + HDF5 round-trip test.
