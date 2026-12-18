# HOROS PROBE-1 — Phase 0.4.5 Runtime Crash Diagnosis Report

**Date:** 2026-12-16  
**Base `main` Commit:** `5276ed7` (PR #145 merged)  
**Branch:** `research/probe1-phase0-4-5-runtime-diagnosis`  
**Status:** Offline diagnostic investigation only (`ZERO` new GPU instances or cloud jobs launched during this diagnosis pass)

---

## 1. Operation A Execution Evidence Table (Modal + Brev)

| Job ID / Run Ref | Provider, Kernel & GPU | Driver | Isaac Sim / Lab | Last Successful Stage | Failure Stage | Exit / Signal | Preserved Logs & Artifacts |
|---|---|---|---|---|---|---|---|
| `phase03g-qual-01` (`ap-0Grik0Wy77eYYe1Ayv7meE`) | Modal Ubuntu 22.04, `4.19.0-gvisor`, `NVIDIA L40S` (`46068 MiB`) | `620.70.10` | `5.1.0.0` / `0.54.2` (`37ddf62`) | Container boot, CUDA (`torch.cuda`), `runtime_preflight` probe | `runtime_preflight` version string mismatch (`5.1.0.0` vs `5.1.0`, `0.54.2` vs `2.3.x`) | `NOT_VERIFIED` | `phase03g_qualification_report.json` (`sha256: 54d86c1a...`) |
| `phase03g-qual-02` (`ap-hbXTR2d5lQvQmQCD3bj0GW`) | Modal Ubuntu 22.04, `NVIDIA L40S` (`48562 MiB` via `torch.cuda`) | `620.70.10` | `5.1.0.0` / `0.54.2` | `runtime_preflight` PASS; `AppLauncher` launched `isaaclab.python.headless.rendering.kit` | `carb.graphics-vulkan.plugin` (`VkResult: ERROR_INCOMPATIBLE_DRIVER`), missing `libXt.so.6`, `omni.physx.plugin` (`no suitable CUDA GPU`) | `returncode=0` (early `SimulationApp.close()` masked failure) | Modal task `stdout`/`stderr` log |
| `phase03g-qual-03` (`ap-u3KAytPzuUeNuhxCCT4rkR`) | Modal Ubuntu 22.04.5, `4.19.0-gvisor`, `NVIDIA L40S` (`46068 MB` Vulkan / `45508 MiB` CUDA) | `620.70.10` | `5.1.0.0` / `0.54.2` | `runtime_preflight` PASS, `libXt.so.6` resolved, `gpu.foundation.plugin` Vulkan initialized (`Graphics API: Vulkan`), `omni.physics.physx.plugin` & `omni.replicator.core` loaded | Native C++ crash in `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` via `omni::usd::UsdManager::createHydraEngine` (`UptimeSeconds = 21`) | `returncode=1` (Breakpad crash; missing report rejected) | Modal `stdout`/`stderr` stack trace (`915145de-69db-4c7a-570ac1a6-a52ef075.dmp` lost on ephemeral container) |
| `phase03g-brev-qual-01` (`horos-probe1-operation-a`, ID `gixntelmwv`) | NVIDIA Brev / AWS `g6e.2xlarge`, **native Linux `6.8.0-1073-aws`** (non-gVisor), `NVIDIA L40S` (`46068 MiB`) | `595.112.13` | `5.1.0.0` / `0.54.2` (`37ddf62`) | Host & container `brev_runtime_preflight.py` (`READY_FOR_BREV_QUALIFICATION`), `vulkaninfo --summary` (`Vulkan 1.3.204`, `NVIDIA L40S`), `gpu.foundation.plugin` Vulkan initialized, `omni.physics.physx.plugin` & `omni.replicator.core` loaded | Native C++ crash in `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` via `omni::usd::UsdContext::newStage()` → `omni::usd::UsdManager::createHydraEngine` (`UptimeSeconds = 11`) | `returncode=-11` (`SIGSEGV`) | Local preserved bundle: `phase03g_qualification_report.json` (`13470 B`, `sha256: 5dfc9750...`), `.manifest.json`, `child.stdout.log`, `child.stderr.log` (`DumpId: 9c1e8be0-5940-4202-2d6de888-b5c6c6f4`), `brev_host_preflight.json`, `brev_container_preflight.json`, `docker_build.log` |

---

## 2. Common Crash Signature (Modal vs. Brev)

Both `phase03g-qual-03` (Modal, `4.19.0-gvisor`, driver `620.70.10`) and `phase03g-brev-qual-01` (Brev/AWS `g6e.2xlarge`, native Linux `6.8.0-1073-aws`, driver `595.112.13`) died with the **exact same native C++ backtrace** during `AppLauncher(headless=True, enable_cameras=True)` initialization of `/opt/IsaacLab/apps/isaaclab.python.headless.rendering.kit`:

```text
026: libomni.usd.so!omni::usd::UsdContext::newStage()+0x17c
014: libomni.usd.so!omni::usd::UsdManager::createHydraEngine(char const*, omni::usd::UsdContext*)+0x85
012: libomni.usd.so!omni::usd::UsdManager::destroyHydraEngine(unsigned int)+0x3b7
009: libomni.hydra.rtx.plugin.so!+0x4459
006-008: libcarb.scenerenderer-rtx.plugin.so!...
004: librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de
001-003: librtx.scenedb.plugin.so!std::vector<std::tuple<char const*, float, float, unsigned int, unsigned int, unsigned int>...>::_M_realloc_insert...
000: libc.so.6!__sigaction+0x50  (SIGSEGV, returncode=-11)
```

---

## 3. Confirmed Findings vs. Hypotheses

### Confirmed Findings
1. **The crash is NOT gVisor-only:** Brev `phase03g-brev-qual-01` ran on a native AWS Linux kernel (`6.8.0-1073-aws`) with `nvidia`, `nvidia_uvm`, `nvidia_modeset`, `nvidia_fs`, and `ecc` kernel modules loaded, `vulkaninfo --summary` passing (`Vulkan 1.3.204`, `NVIDIA L40S`, driver `595.112.13`), and zero `"nvidia kernel module is not loaded"` warnings — yet it crashed at the exact same symbol (`librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de`).
2. **Both failing environments used post-R580 driver branches:** Modal used `620.70.10` and Brev's AWS DLAMI used `595.112.13`. Neither tested environment ran Isaac Sim `5.1.0`'s validated **R580 production branch (`580.65.06+`)**.
3. **Codebase bypassed Kit's driver-version check:** `Research-003/scripts/run_phase03g_qualification.py:136` sets `kit_args = "--/rtx/verifyDriverVersion/enabled=false"`, suppressing Isaac Sim `5.1.0`'s built-in driver compatibility gate and allowing `gpu.foundation.plugin` to proceed into `librtx.scenedb.plugin.so` on unvalidated R595/R620 drivers.
4. **Crash-safe supervisor works end-to-end:** On Brev `phase03g-brev-qual-01`, `--supervised` captured full `stdout`/`stderr`, survived child `SIGSEGV`, wrote `overall_status: "FAIL"` with `01_modal_gpu_allocation_and_identity=PASS`, `02..10=NOT_VERIFIED`, `11_artifact_persistence_and_integrity=PASS`, and verified the detached SHA-256 manifest (`5dfc9750dfa37662c1cd36c4d82d5cc6ae060762c871176fe656b67cbdfe206f`, `13470` bytes).
5. **Container build & storage operational findings on Brev/AWS:**
   - `isaaclab.sh` runs `set -e` and `tabs 4`, which fails with `'ansi+tabs': unknown terminal type.` when `TERM=dumb` in non-interactive `docker build`; passing `TERM=xterm` resolves it without changing pinned dependencies.
   - Docker 29 uses `/var/lib/containerd` (containerd overlayfs snapshotter) for image extraction; on `g6e.2xlarge`, `/var/lib/containerd` must reside on `/opt/dlami/nvme` (391 GB free) rather than `/dev/root` (62 GB free).

### Hypotheses (Remaining Uncertainties)
1. **H1 — Primary Most Likely Cause (R595/R620 vs. R580 Driver ABI Mismatch):** Isaac Sim `5.1.0` (`Kit 107.3.3`, `lib_isaacSim_buildVersion = 5.1.0-rc.19`) RTX SceneDB (`librtx.scenedb.plugin.so`) segfaults during `carbOnPluginStartup` on R595 (`595.112.13`) and R620 (`620.70.10`) drivers due to driver/Vulkan-RTX ABI incompatibility outside the validated R580 (`580.65.06+`) branch. *Status: Unverified until tested live on an R580 (`580.65.06`–`580.x`) native Linux L40S/L4/RTX 4090 host.*
2. **H2 — Secondary Container/Kit Factor (Headless Rendering Kit / ComputeCache / IPC):** `carb.windowing-glfw.plugin` logged 6 startup warnings (`failed to open the default display`), and `docker run` did not pass `--ipc=host` or mount `~/.nv/ComputeCache` / `/isaac-sim/.cache`. While GLFW warnings are normal in headless mode, missing `ComputeCache` or Kit experience flags (`isaaclab.python.headless.rendering.kit` vs `--no-window`) could contribute if R580 alone does not resolve the crash.
3. **H3 — `--physics-only` Path:** Running `AppLauncher(headless=True, enable_cameras=False)` + `LivePegInHoleSceneSpec(enable_cameras=False)` + `sim.step(render=False)` may avoid `createHydraEngine` / `librtx.scenedb.plugin.so` and validate Stages 2–6 independently. *Status: `NOT_VERIFIED` live.*

---

## 4. `--physics-only` Path Audit

Inspected `Research-003/scripts/run_phase03g_qualification.py` and `Research-003/src/probe1_3d/isaac_live_scene.py`:
- When `--physics-only` is passed:
  - `_launch_isaaclab_app(enable_cameras=False)` omits `enable_cameras=True`.
  - `LivePegInHoleSceneSpec(enable_cameras=False)` sets `wrist_cam_cfg = None` and `workspace_cam_cfg = None` (zero `CameraCfg` instances).
  - Physics loop calls `sim.step(render=False)`.
  - `obs["rgbd_frames_valid"] = None` and `obs["rtx_rendering_verified"] = None`.
  - `evaluate_eleven_point_runtime_evidence()` marks `04_rtx_rendering_capability` and `10_camera_rgbd_frames` as **`NOT_VERIFIED`**, and `_aggregate_eleven_checks()` returns **`NOT_VERIFIED`** (never `PASS`), with exit code `1`.
- Verified offline by `audit_physics_only_report()` and automated regression tests in `test_phase045_runtime_diagnosis.py`.

---

## 5. Modal-First Physics-Only Plan & Mode-Aware Hardening (2026-12-17)

Following two consecutive Brev AWS `g6e.2xlarge` provisioning failures (`5r5uaqkqbd` and `dpevfzuoij`, both `internal server error` during `brev create` readiness wait), the next recommended live experiment—pending explicit founder authorization—is **Modal L40S physics-only qualification** (`job_kind="physics_pass"`).

### Official Documentation & Architecture Findings
- **Modal gVisor GPU Support:** Modal's published GPU runtime supports Vulkan and NVIDIA Omniverse workloads; prior Modal runs (`phase03g-qual-03`) already verified `torch.cuda`, `vulkaninfo` / `gpu.foundation.plugin` Vulkan initialization, and `omni.physics.physx.plugin` loading on Modal L40S.
- **Pinned Isaac Lab Minimal Headless Experience (`isaaclab.python.headless.kit`):** This experience still enables Vulkan and includes RTX-related renderer configuration; its documented distinction from `isaaclab.python.headless.rendering.kit` is that **no scene delegate is created**. Therefore, a native Hydra/RTX crash remains a `FAIL` even if earlier physics checks pass.

### Pinned Physics-Only Startup Configuration
Implemented in `Research-003/scripts/run_phase03g_qualification.py` (`build_physics_only_launch_config`) and wired to `modal_sim_app.py --job-kind physics_pass` (`build_modal_worker_command`):
- **Experience:** `isaaclab.python.headless.kit` (logged at startup as `[HOROS] Selected Kit experience: ...` and recorded in `measurements.selected_experience`).
- **Flags & Environment:** `headless=True`, `enable_cameras=False`, `ENABLE_CAMERAS=0`, `XR=0`, `LIVESTREAM=0`.
- **Simulation Stepping:** `sim.step(render=False)` exclusively; zero `CameraCfg` / RGB-D sensors initialized.
- **Driver Verification:** `--allow-unverified-driver-bypass` is **not** used and Kit's native driver verification (`verifyDriverVersion`) is preserved.

### Mode-Aware Driver Policy
Implemented in `Research-003/src/probe1_3d/runtime_preflight.py` (`evaluate_runtime_compatibility(..., physics_only=...)`) and `run_phase03g_qualification.py`:
- **`strict_full_rendering` (default, `physics_only=False`):** Preserved unchanged; requires validated R580 (`580.65.06 <= version < 581.0.0`).
- **`diagnostic_physics_only` (`physics_only=True`):** Still requires a detected NVIDIA driver `>= 580.65.06`, allows post-R580 drivers (e.g. Modal `620.70.10`) with explicit warning `DIAGNOSTIC_PHYSICS_ONLY_DRIVER_EXCEPTION` (`full_rendering_qualified=False`), records `actual_driver_version`, and reports separate statuses (`physics_only_status`, `rtx_rendering_status`, `rgbd_status`).

### Offline Tests & Modal Dry-Run Verification
- **Offline Test Suite (`Research-003/tests`):** **`240 passed, 3 skipped in 22.37s`** (including `Research-003/tests/test_modal_physics_only_plan.py`).
- **Modal Dry-Run (`modal_sim_app.py --job-id phase03g-modal-phys-01 --job-kind physics_pass --max-duration-seconds 900 --max-spend-usd 5.0`):** Returned `DRY_RUN_ONLY`, `gpu_provisioned: false`, `credits_spent: 0.0`, `estimated_runtime_compute_cost_usd: 0.575`.

### Proposed Live Execution Command (Awaiting Founder Authorization)
```bash
PYTHONPATH=Research-003/src python Research-003/scripts/modal_sim_app.py \
  --job-id phase03g-modal-phys-01 \
  --job-kind physics_pass \
  --max-duration-seconds 900 \
  --max-spend-usd 5.0 \
  --execute \
  --accept-nvidia-eula \
  --eula-accepted-at <UTC_ISO8601_TIMESTAMP> \
  --eula-source founder_explicit_authorization \
  --approve-remote-image-build \
  --approve-gpu-provisioning \
  --approve-paid-job-execution \
  --approve-remote-artifact-write \
  --approver <APPROVER_IDENTITY>
```

### Cost Estimate & Remaining Blockers
- **Cost Estimate:** `$0.575` estimated L40S compute for `900s` at `$2.30/hr` (within `$5.00` proposed budget; cold image build/teardown excluded and not a hard Modal billing cap).
- **Remaining Blockers:**
  1. Explicit founder authorization for the live Modal L40S `physics_pass` run.
  2. Live verification of Stages A–H (image/env, `isaaclab.python.headless.kit` startup, USD stage, CUDA PhysX, 50 steps, Franka peg-in-hole articulation/gravity/contact, shutdown/artifacts).
- **Fallback Decision:** If Modal fails due to a verified gVisor/`nvproxy` limitation or unavoidable driver incompatibility, preserve all logs, identify the exact failing API/plugin, stop Modal simulator qualification, continue Modal model training independently, and evaluate non-AWS Brev providers (do **not** retry AWS `g6e.2xlarge`).
