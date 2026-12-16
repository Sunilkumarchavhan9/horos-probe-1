# HOROS PROBE-1 — Brev Environment Compatibility Report

**Date:** 2026-12-16  
**Target Instance:** `g6e.2xlarge` (`aws`, `NVIDIA L40S` 48 GB VRAM, 64 GB RAM, 8 vCPUs, `x86_64`)

---

## 1. Compatibility Against HOROS Pinned Stack
- **Architecture & OS:** `x86_64`, Ubuntu `22.04` LTS (verified in `brev_runtime_preflight.py` and `runtime_preflight.py`).
- **GPU & VRAM:** `NVIDIA L40S` (`48 GB` VRAM, Ada Lovelace Compute Capability `8.9`) — exceeds `16 GB` minimum and `24 GB` dual-RGB-D target, and passes `_is_rt_capable_gpu()`.
- **System RAM & Disk:** `64 GB` RAM (exceeds `32 GiB` minimum, matches `64 GB` preferred) + `--min-disk 150` (`150 GB` > `50 GiB` minimum).
- **Container & Qualification Scripts:** `Dockerfile.isaaclab23` (Python `3.11.11`, `torch==2.7.0+cu128`, `isaacsim==5.1.0`, Isaac Lab `v2.3.2` `37ddf62`, `franka_ros` `ddd2fff`), `brev_runtime_preflight.py`, `run_phase03g_qualification.py --supervised`, and `HumanApprovalGate` are all compatible and preserved unchanged.

## 2. Remaining Blockers / Uncertainties (Verified Live Upon Provisioning)
1. **Brev CLI Authentication:** `brev login` browser flow was not completed within the 5-minute timeout.
2. **Host NVIDIA Driver Version on `g6e.2xlarge`:** Must be verified live via `brev_runtime_preflight.py --host-only` to confirm `driver >= 580.65.06` (R580) and native `nvidia` kernel module + Vulkan ICD.
3. **Live 11/11 Qualification:** Isaac Sim 5.1.0 + RTX Hydra + Franka + PhysX + dual RGB-D rendering remains `NOT_VERIFIED` until authorized Operation A completes.
