# HOROS PROBE-1 — Phase 0.4.8 R580 Live Runtime Validation Plan

**Date:** 2026-12-16  
**Branch:** `research/probe1-phase0-4-8-r580-live-validation`  
**Base `main` Commit:** `fcbb170` (PR #148 merged)  
**Status:** Offline preparation only (`ZERO` GPUs provisioned, `ZERO` cloud credits spent)

---

## 1. Epistemic Distinction

- **Verified Facts:**
  - `phase03g-qual-03` (Modal, `4.19.0-gvisor`, driver `620.70.10`) and `phase03g-brev-qual-01` (Brev AWS `g6e.2xlarge`, native Linux `6.8.0-1073-aws`, driver `595.112.13`) both terminated with `SIGSEGV` inside `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` during `omni::usd::UsdManager::createHydraEngine`.
  - All pinned versions (`isaacsim==5.1.0.0`, `isaaclab==0.54.2` at `37ddf626...`, `franka_ros` at `ddd2fffd...`, Python `3.11.11`, PyTorch `2.7.0+cu128`) are preserved.
  - `runtime_preflight.py`, `brev_runtime_preflight.py`, and `phase048_r580_validation.py` enforce `580.65.06 <= driver < 581.0.0`.
- **Leading Hypothesis (Unverified Live):**
  - The crash is caused by a compatibility mismatch between post-R580 driver branches (`595.x`/`620.x`) and Isaac Sim `5.1.0` / Kit `107.3.3` RTX SceneDB (`librtx.scenedb.plugin.so`). This remains a hypothesis until tested live on an R580 native Linux host.
- **Actions Not Yet Performed:**
  - Live R580 host provisioning, `Dockerfile.isaaclab23` build on R580, `--physics-only` smoke test, and Operation A.

---

## 2. Staged Execution Sequence (Pending Explicit Founder Authorization)

- **Budget Ceiling (Proposed for Physics-Only Experiment):** `$5.00 USD`, max `45 minutes` wall-clock.
- **Stage A — Host-Only Verification (Non-Provisioning / Live Host Check):**
  Run `brev_runtime_preflight.py --host-only --skip-vulkan`; fail closed (`DRIVER_MISMATCH`) unless `580.65.06 <= driver < 581.0.0`.
- **Stage B — Container Validation:**
  Build `Dockerfile.isaaclab23` (`TERM=xterm`, `ACCEPT_EULA=Y`, `OMNI_KIT_ACCEPT_EULA=YES`), run inside-container preflight + `vulkaninfo --summary`.
- **Stage C — Physics-Only Smoke Test (`--physics-only`):**
  Run `run_phase03g_qualification.py --supervised --physics-only --execute ...`. Checks `01`–`03`, `05`–`09`, `11` must `PASS`; `04` and `10` must remain `NOT_VERIFIED`. **If Stage C fails, STOP immediately (`should_proceed_to_operation_a` blocks Stage D).**
- **Stage D — Full 11-Point Operation A Qualification:**
  Proceed **only** if Stage C passed AND the founder explicitly authorizes Operation A within budget. Preserve all logs, metadata, and detached SHA-256 manifest, then delete the instance and verify `brev ls` = 0 instances.
