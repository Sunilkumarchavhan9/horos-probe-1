# HOROS PROBE-1 — Phase 0.4.6 NVIDIA Brev Runtime Preparation

**Date:** 2026-12-15  
**Base `main` Commit:** `2972be7109b3f0aa899c746427bc15c33c9b187b` (PR #139 merged)  
**Branch:** `research/probe1-phase0-4-6-brev-runtime-preparation`  
**Cloud Spend:** **`$0.00`** (preparation-only; no Brev instance provisioned)

---

## 1. Why NVIDIA Brev Is Targeted After Phase 0.4.5
Phase 0.4.5 established that Modal's `4.19.0-gvisor` (`nvproxy`) + driver `620.70.10` crashed natively inside `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` during `omni::usd::UsdManager::createHydraEngine` (`phase03g-qual-03`).  
NVIDIA Brev provides **native Ubuntu 22.04 LTS Linux VMs** with pre-installed Docker, NVIDIA Container Toolkit (`--gpus all`), and persistent workspace storage (`/home/ubuntu/workspace`), avoiding gVisor's `nvproxy` layer.

---

## 2. Brev Target Runtime Baseline & Pinned Stack (Unchanged)
All existing pins in `Research-003/docker/Dockerfile.isaaclab23` and `Research-003/src/probe1_3d/runtime_preflight.py` are preserved unchanged:

| Component | Required / Pinned Value | Enforcement |
|---|---|---|
| OS & Arch | Ubuntu `22.04` LTS (`x86_64`), `glibc >= 2.35` | `runtime_preflight.py` |
| Kernel | Native Linux kernel (non-gVisor), `nvidia` kernel module loaded | `brev_runtime_preflight.py` |
| GPU & VRAM | RT-capable NVIDIA GPU (`L40S` 48 GB preferred; `>= 16384 MiB` min, `A100`/`H100` rejected) | `runtime_preflight.py` |
| NVIDIA Driver | Production Branch `>= 580.65.06` (R580 recommended; verify exact version on Brev host) | `runtime_preflight.py` |
| Host RAM & Disk | `>= 32.0 GiB` RAM (64 GB preferred), `>= 50.0 GiB` free disk | `runtime_preflight.py` |
| Container Runtime | Docker + `nvidia-container-toolkit` (`nvidia` runtime, `NVIDIA_DRIVER_CAPABILITIES=all`) | `brev_runtime_preflight.py` |
| Python / Torch | `Python 3.11.11` (SHA-256 verified), `torch==2.7.0+cu128`, `torchvision==0.22.0+cu128`, `torchaudio==2.7.0+cu128` | `Dockerfile.isaaclab23` |
| Simulator | `isaacsim[all,extscache]==5.1.0` (`5.1.0` / `5.1.0.0`), Isaac Lab `v2.3.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`), `franka_ros` (`ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`) | `Dockerfile.isaaclab23` + `runtime_preflight.py` |

---

## 3. Persistent Storage & Crash Artifact Layout on Brev
On Brev, ephemeral container layers do not survive container stops/restarts, whereas `/home/ubuntu/workspace` is persistent on the instance:
- **Host Persistent Root:** `/home/ubuntu/workspace/horos_artifacts`
- **Container Bind Mount:** `-v /home/ubuntu/workspace/horos_artifacts:/vol/sim_outputs` and `-v /home/ubuntu/workspace/horos_kit_cache:/vol/kit_cache`
- **Preserved Artifacts:**
  - Qualification reports & detached SHA-256 manifests (`phase03g_qualification_report.json`, `.manifest.json`)
  - Archived prior reports (`archive/`)
  - Supervisor execution metadata (`phase03g_execution_metadata.json`)
  - Continuous child `stdout` / `stderr` logs (`<job_id>_child.stdout.log`, `<job_id>_child.stderr.log`)
  - Breakpad crash dumps if any (`-v /home/ubuntu/workspace/horos_kit_logs:/opt/isaac_venv/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1`)

---

## 4. Safeguards & Unresolved Uncertainties
- **Safeguards Preserved:** Out-of-process crash-safe supervisor (`--supervised`), `job_id` consistency checks, detached SHA-256 manifest verification, and fail-closed `--physics-only` auditing (`04_rtx_rendering_capability` and `10_camera_rgbd_frames` remain `NOT_VERIFIED` if skipped).
- **Actual Uncertainties (Must Be Verified on Live Brev Host Before Paid Qualification):**
  1. Exact NVIDIA driver version pre-installed on the chosen Brev L40S instance (must be `>= 580.65.06`; if Brev runs `620.x` or `< 580.65.06`, verify compatibility first).
  2. Whether Brev's default `L40S` host exposes `/usr/share/vulkan/icd.d/nvidia_icd.json` and passes `vulkaninfo --summary` inside Docker `--gpus all`.
  3. Exact Brev instance hourly rate and region availability at the moment of provisioning (check Brev console before starting).
