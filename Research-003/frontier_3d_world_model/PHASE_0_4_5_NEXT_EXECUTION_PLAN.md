# HOROS PROBE-1 — Phase 0.4.5 Next Execution Plan

**Date:** 2026-12-16  
**Base `main` Commit:** `5276ed7` (PR #145 merged)  
**Status:** `PENDING_FOUNDER_AUTHORIZATION` (`ZERO` active GPU instances; `horos-probe1-operation-a` deleted)

---

## 1. Epistemic Ledger

### Confirmed
- `Dockerfile.isaaclab23` builds cleanly with Python `3.11.11`, PyTorch `2.7.0+cu128`, Isaac Sim `5.1.0.0`, Isaac Lab `0.54.2` (`37ddf62`), `libxt6`, `libegl1`, `libglx-mesa0`, and `/etc/vulkan/icd.d/nvidia_icd.json` when `TERM=xterm` is passed to `./isaaclab.sh --install`.
- On **both** Modal L40S (`4.19.0-gvisor`, driver `620.70.10`) and NVIDIA Brev AWS `g6e.2xlarge` L40S (native Linux `6.8.0-1073-aws`, driver `595.112.13`, `Vulkan 1.3.204`), `gpu.foundation.plugin` initializes Vulkan, and then `omni::usd::UsdManager::createHydraEngine` crashes with `SIGSEGV` in `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de`.
- Out-of-process crash-safe supervision (`--supervised`), stale-report archival/rejection, detached SHA-256 manifests, and `--physics-only` fail-closed semantics are verified.

### Unknown / Unverified
- Whether Isaac Sim `5.1.0` full 11/11 Operation A qualification passes on a **native Linux Ubuntu 22.04 host with a pinned R580 driver (`580.65.06`–`580.x`)**.
- Whether `--physics-only` (`enable_cameras=False`, `sim.step(render=False)`) completes Stages 2–6 without triggering `librtx.scenedb.plugin.so`.

---

## 2. Reproducible Path Toward Passing Operation A (DO NOT EXECUTE WITHOUT APPROVAL)

### Step 1 — Pre-Execution Code Hygiene (Offline, Before Any Paid GPU Launch)
1. Update `Dockerfile.isaaclab23` to pass `TERM=xterm` to `./isaaclab.sh --install` (preventing `tabs 4` `'ansi+tabs': unknown terminal type.` failure under `TERM=dumb`).
2. Gate or remove `--/rtx/verifyDriverVersion/enabled=false` in `run_phase03g_qualification.py` so Kit does not silently bypass driver-version checks on `595.x`/`620.x`.
3. Add an explicit R580 driver-branch guard (`580.x`, `>= 580.65.06`) in `brev_runtime_preflight.py` / `runtime_preflight.py` for Isaac Sim `5.1.0` RTX runs so incompatible `595.x`/`620.x` hosts fail preflight at `$0` compute before launching Kit.

### Step 2 — Provision Native Linux Host with Pinned R580 Driver (`580.65.06`–`580.x`)
- **Target:** AWS EC2 `g6e.2xlarge` (L40S 48 GB) or Brev `g6e.2xlarge` with `/var/lib/containerd` placed on `/opt/dlami/nvme` (391 GB free).
- **Mandatory Host Driver Check:** Verify `nvidia-smi` reports `580.xx` (`>= 580.65.06` and `< 590.00`). If the DLAMI ships `595.x`, install/pin `nvidia-driver-580-server` (or `580.65.06+`) and reboot before running Docker.

### Step 3 — Staged Live Verification Inside Container
1. Run `brev_runtime_preflight.py --no-docker` + `vulkaninfo --summary` -> require `READY_FOR_BREV_QUALIFICATION`.
2. **Stage A (`--physics-only` smoke, ~2 min):** Run `run_phase03g_qualification.py --supervised --physics-only` with `--ipc=host` and mounted `/vol/nv_computecache:/root/.nv/ComputeCache` to verify Kit startup + USD stage + PhysX + Franka articulation without RTX cameras.
3. **Stage B (Full 11-point Operation A, ~5 min):** Run `run_phase03g_qualification.py --supervised --job-id phase03g-r580-qual-01` (with `enable_cameras=True`) and verify all 11/11 checks `PASS` + SHA-256 manifest match before authorizing Operations B or C.
4. Immediately `brev stop` / `brev delete` or terminate the EC2 instance after copying artifacts locally.
