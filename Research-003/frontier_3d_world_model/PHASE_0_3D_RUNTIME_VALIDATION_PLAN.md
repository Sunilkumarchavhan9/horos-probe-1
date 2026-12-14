# HOROS PROBE-1 — Phase 0.3D Runtime Validation Plan

**Target Runtime:** Isaac Sim `5.1.0` + Isaac Lab `v2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`) + Python `3.11.11` on Modal `L40S`
**Governance:** Every remote/paid/EULA step requires explicit human approval (`HumanApprovalGate`).

---

## 1. Runtime Validation Sequence

| Stage | Action | Required Gate | Expected Artifact |
|---|---|---|---|
| **Stage 0** | Local CPU tests & dry-run (`modal_sim_app.py --job-id ...`) | None (offline) | `DRY_RUN_ONLY` JSON plan |
| **Stage 1** | Remote Modal image build (`Dockerfile.isaaclab23`) | `approve_remote_image_build` + `nvidia_eula_accepted` | Built Modal image digest |
| **Stage 2** | Modal L40S worker startup & `runtime_preflight` | `approve_gpu_provisioning` | `READY_FOR_SMOKE_TEST` |
| **Stage 3** | Headless `AppLauncher` + `SimulationContext` + `InteractiveScene` | `nvidia_eula_accepted` + `approve_paid_job_execution` | `A_app_launcher`, `B_simulation_context` |
| **Stage 4** | Franka articulation + peg/hole rigid-body initialization + step | `approve_paid_job_execution` | `C_franka_articulation`, `D_peg_hole_rigid_body_scene` |
| **Stage 5** | Contact sensor (`force_matrix_w`/`net_forces_w`) & RGB-D capture | `approve_paid_job_execution` + `approve_remote_artifact_write` | `phase03b_smoke_test_report.json` |

---

## 2. Required Checks & Acceptance Criteria

1. **Runtime & GPU Attestation:**
   - `isaacsim == 5.1.0`, `isaaclab == v2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`), `python == 3.11.11`, `gpu_name == NVIDIA L40S`, `cuda_available == True`, `vulkan_icd_present == True`.
2. **Franka Articulation:**
   - `franka.is_initialized == True`, `franka.num_joints >= 7`, finite `joint_pos` / `joint_vel`, responsive to a small `set_joint_position_target()` perturbation.
3. **Peg & Hole Rigid Bodies:**
   - `table.is_initialized == True`, `peg.is_initialized == True`, all 4 `hole_wall_*` prims `is_initialized == True`, zero NaN root states after stepping.
4. **Contact Sensing (Non-Zero Contact Test):**
   - Place peg in controlled contact with `hole_wall_pos_x` or step until peg contacts fixture/table; verify `net_forces_w` and `force_matrix_w` contain finite non-zero forces (`> 0.0` N) when in contact and `0.0` N when separated.
5. **RGB-D Cameras (`wrist_rgbd`, `workspace_rgbd`):**
   - `rgb` shape `(1, 180, 320, 3|4)`, finite; `distance_to_image_plane` shape `(1, 180, 320)`, finite, strictly `> 0.0` m, and visual/numeric confirmation that peg & hole are within FOV.
6. **Clean Shutdown & Isolation:**
   - `simulation_app.close()` completes without segfault; `task_trajectories_recorded == 0`.

---

## 3. Failure Handling

- **Stage 0 Failure:** Abort before Omniverse import; emit `BLOCKED` JSON with `blocking_reasons`.
- **Vulkan/RTX Failure on Modal:** Record `headless_rgbd_verified = False` in attestation, flush logs to `/vol/sim_outputs/smoke_test_reports`, and stop before any data collection.
- **Timeout / Unhandled Exception:** `finally:` block enforces `simulation_app.close()`, and `modal_sim_app.py` commits `sim_outputs_volume` and `kit_cache_volume` before exiting.
