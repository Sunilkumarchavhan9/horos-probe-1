# HOROS PROBE-1 — Phase 0.4.5 Runtime Crash Diagnosis Report

**Date:** 2026-12-15  
**Base `main` Commit:** `eca46ba8e61d6d6e46acef0033f2549388db2f51` (PR #138 merged)  
**Branch:** `research/probe1-phase0-4-5-runtime-diagnosis`  
**Status:** Diagnostic investigation only (`ZERO` paid GPU jobs launched in Phase 0.4.5)

---

## 1. Operation A Execution Evidence Table (Confirmed vs. Missing)

| Job ID / App ID | Runtime & GPU | Driver | Isaac Sim / Lab | Last Successful Stage | Failure Stage | Exit / Signal | Available Logs & Reports | Missing Evidence |
|---|---|---|---|---|---|---|---|---|
| `phase03g-qual-01` (`ap-0Grik0Wy77eYYe1Ayv7meE`) | Modal Ubuntu 22.04, `4.19.0-gvisor`, `NVIDIA L40S` (`46068 MiB`) | `620.70.10` | `5.1.0.0` / `0.54.2` (`37ddf62`) | Container boot, CUDA (`torch.cuda`), `runtime_preflight` data collection | `runtime_preflight` version string mismatch (`5.1.0.0` vs `5.1.0`, `0.54.2` vs `2.3.x`) | `NOT_VERIFIED` | Archived `smoke_test_reports/phase03g-qual-01/phase03g_qualification_report.json` (`sha256: 54d86c1a...`) | Live Isaac Sim startup (never reached) |
| `phase03g-qual-02` (`ap-hbXTR2d5lQvQmQCD3bj0GW`) | Modal Ubuntu 22.04, `NVIDIA L40S` (`48562 MiB` via `torch.cuda`) | `620.70.10` | `5.1.0.0` / `0.54.2` | `runtime_preflight` PASS; `AppLauncher` launched `isaaclab.python.headless.rendering.kit` | `carb.graphics-vulkan.plugin` (`VkResult: ERROR_INCOMPATIBLE_DRIVER`), missing `libXt.so.6`, `omni.physx.plugin` (`no suitable CUDA GPU`) | `returncode=0` (early `SimulationApp.close()` `SystemExit(0)` masked failure) | Modal run `stdout`/`stderr` in task log; stale `qual-01` report untouched after archival | Fresh `qual-02` JSON report (suppressed by `SimulationApp.close()`) |
| `phase03g-qual-03` (`ap-u3KAytPzuUeNuhxCCT4rkR`) | Modal Ubuntu 22.04.5, `4.19.0-gvisor`, `NVIDIA L40S` (`46068 MB` Vulkan / `45508 MiB` CUDA) | `620.70.10` | `5.1.0.0` / `0.54.2` | `runtime_preflight` PASS, `libXt.so.6` resolved, **Vulkan GPU Foundation initialized** (`Graphics API: Vulkan`), `omni.physics.physx.plugin` & `omni.replicator.core` loaded | Native C++ crash in `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` via `omni::usd::UsdManager::createHydraEngine` (`UptimeSeconds = 21`) | `returncode=1` (Breakpad crash; `modal_sim_app.py` rejected missing report) | Full `stdout`/`stderr` crash stack trace; archived prior report in `smoke_test_reports/archive/prior_20261215T124617Z_*` | Breakpad `.dmp` (`/opt/isaac_venv/.../915145de-69db-4c7a-570ac1a6-a52ef075.dmp`, `3277408 B`) not persisted off ephemeral container; `vulkaninfo --summary` output |

---

## 2. Confirmed Facts vs. Hypotheses

### Confirmed Observations
1. `NVIDIA L40S` hardware, `CUDA`, `libXt.so.6`, and `gpu.foundation.plugin` Vulkan initialization (`Driver Version: 620.70.10 | Graphics API: Vulkan`) all succeeded on Modal in `phase03g-qual-03`.
2. Immediately before the crash, `rtx.neuraylib.plugin` logged: `It appears that the "nvidia" kernel module is not loaded.`
3. The fatal crash occurred natively inside `omni::usd::UsdManager::createHydraEngine` → `libomni.hydra.rtx.plugin.so` → `libcarb.scenerenderer-rtx.plugin.so` → `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de`.
4. With PR #138 merged (`eca46ba`), an out-of-process supervisor (`--supervised`) persists pre-launch metadata, captures continuous `stdout`/`stderr` logs, survives child `SIGSEGV`/`os._exit(139)`, writes a `FAIL` JSON report with detached SHA-256 manifest, and rejects stale reports.

### Remaining Hypotheses (Unverified Until Isolated Runtime Test)
1. **H1 (Driver ABI mismatch):** Modal host driver `620.70.10` is outside Isaac Sim `5.1.0`'s validated R580 (`580.65.06+`) driver branch; bypassing `--/rtx/verifyDriverVersion/enabled=false` allowed GPU Foundation to start, after which `librtx.scenedb.plugin.so` faulted on `620.70.10`.
2. **H2 (gVisor `nvproxy` / missing `nvidia` kernel module visibility):** `librtx.scenedb.plugin.so` or `rtx.neuraylib.plugin` relies on kernel-module/ioctl behavior or `/proc/driver/nvidia` / `lsmod` semantics not exposed identically by `4.19.0-gvisor`.
3. **H3 (Physics-only bypasses `createHydraEngine`):** Running `AppLauncher(headless=True, enable_cameras=False)` + `LivePegInHoleSceneSpec(enable_cameras=False)` + `sim.step(render=False)` may avoid `librtx.scenedb.plugin.so` entirely (`NOT_VERIFIED` until executed live).

---

## 3. Eleven-Stage Startup & Rendering Diagnostic Matrix

Defined in code at `Research-003/src/probe1_3d/phase045_runtime_diagnosis.py` (`ELEVEN_STAGE_DIAGNOSTIC_MATRIX`):

| Stage | Name | Local CPU Testable? | Requires Approved GPU? |
|---|---|---|---|
| 1 | Python process startup and dependency imports | Yes (`can_run_without_gpu=True`) | No |
| 2 | Isaac Sim Kit startup and clean shutdown | No | Yes |
| 3 | Empty USD stage creation | No | Yes |
| 4 | Empty Isaac Lab `SimulationContext` initialization | No | Yes |
| 5 | Empty scene with physics stepping and rendering disabled | No | Yes |
| 6 | Franka asset loading without rendering | No | Yes |
| 7 | RTX Hydra engine initialization (`createHydraEngine`) | No | Yes |
| 8 | Headless RTX rendering without cameras | No | Yes |
| 9 | Single RGB camera initialization | No | Yes |
| 10 | Single depth camera initialization | No | Yes |
| 11 | Complete two-camera RGB-D scene | No | Yes |

---

## 4. `--physics-only` Path Audit

Inspected `Research-003/scripts/run_phase03g_qualification.py` and `Research-003/src/probe1_3d/isaac_live_scene.py`:
- When `--physics-only` is passed:
  - `_launch_isaaclab_app(enable_cameras=False)` omits `enable_cameras=True`.
  - `LivePegInHoleSceneSpec(enable_cameras=False)` sets `wrist_cam_cfg = None` and `workspace_cam_cfg = None` (zero `CameraCfg` instances).
  - Physics loop calls `sim.step(render=False)`.
  - `obs["rgbd_frames_valid"] = None` and `obs["rtx_rendering_verified"] = None`.
  - `evaluate_eleven_point_runtime_evidence()` marks `04_rtx_rendering_capability` and `10_camera_rgbd_frames` as **`NOT_VERIFIED`**, and `_aggregate_eleven_checks()` returns **`NOT_VERIFIED`** (never `PASS`), with exit code `1`.
- Verified by `audit_physics_only_report()` and automated regression tests in `test_phase045_runtime_diagnosis.py`.
