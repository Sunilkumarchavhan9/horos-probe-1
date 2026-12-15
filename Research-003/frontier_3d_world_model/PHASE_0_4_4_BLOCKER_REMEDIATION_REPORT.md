# HOROS PROBE-1 — Phase 0.4.4 Blocker Remediation Report

**Branch:** `research/probe1-phase0-4-4-blocker-remediation`
**Base `main` Commit:** `7756451` (Phase 0.4.3 merged)
**Cloud Activity:** **ZERO** (no Modal jobs, no remote image builds, no GPU provisioning, no EULA acceptance).

---

## 1. Blocker Status Matrix

| Blocker | Status | Summary of Remediation |
|---|---|---|
| **B-02** (`AppLauncher` lifecycle) | **FIXED BUT NOT LIVE-VERIFIED** | Moved `AppLauncher` init/close to `IsaacLabEpisodeBackend.start()` / `close()` once per `collect_franka_peginhole_trajectories()` call; single `SimulationApp` reused across episodes. |
| **B-03** (Franka peg attachment) | **FIXED BUT NOT LIVE-VERIFIED** | Added `PegHandAttachmentSpec` (`rigid_tool_mount`, NOT a physical gripper grasp), `attach_peg_to_hand_usd()` (`UsdPhysics.FixedJoint` to `panda_hand`), and `verify_peg_hand_attachment()` per step + post-reset. |
| **B-04** (Actual PhysX verification) | **FIXED BUT NOT LIVE-VERIFIED** | Added `extract_live_physx_effective_config()` querying `peg.root_physx_view.get_masses()`, `peg.data.root_pos_w`, and `pxr.UsdPhysics.MaterialAPI` / `UsdGeom` instead of echoing `scene_spec`. |
| **B-05** (EULA preflight safety) | **FIXED AND TESTED** | Updated `modal_sim_app.py` to enforce `gate.require_valid_eula_record()` locally before `app.run()` for `phase03g_qualification`, `phase043_smoke_collection`, and `phase043_pilot_collection`. |
| **B-06** (End-effector body index) | **FIXED AND TESTED** | Added `resolve_body_index(franka, "panda_hand")` using `find_bodies()` / `body_names`; removed `-1` fallback and fail-closed on missing/ambiguous bodies. |
| **B-07** (Safe Franka controller) | **FIXED AND TESTED** | Added Franka Panda 7-DoF pos/vel/acc limits, `compute_dls_ik_step()` with SVD singularity rejection, explicit `ControllerStepResult` clipping/rejection telemetry. |

---

## 2. Before / After Code Review Summary

- **`isaac_live_scene.py`:** Added `PegHandAttachmentSpec`, rigid-body relative-transform math, and `attach_peg_to_hand_usd()`.
- **`franka_peginhole_controller.py`:** Replaced open-loop joint deltas with DLS IK (`compute_franka_7dof_fk_and_jacobian`, `compute_dls_ik_step`) + Franka Panda position/velocity/acceleration limits + `ControllerStepResult`.
- **`trajectory_collector.py`:** Replaced per-episode `AppLauncher` with `start()`/`close()` process lifecycle, replaced `body_state_w[0, -1]` with `resolve_body_index()`, replaced `scene_spec` echo with `extract_live_physx_effective_config()`, and added partial `.h5` cleanup on episode failure.
- **`modal_sim_app.py`:** Extended local `gate.require_valid_eula_record()` gate before `app.run()` to all `phase043_*` collection job kinds.
