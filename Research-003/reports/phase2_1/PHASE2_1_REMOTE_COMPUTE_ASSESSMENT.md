# HOROS PROBE-1 — Phase 2.1 Remote Compute Assessment

- **Status:** `BLOCKED` (awaiting owner approval to provision or attach a remote Ubuntu 22.04 GPU runtime)
- **Date:** 2026-12-27
- **Branch:** `research/probe1-p21-remote-sim-bringup` (base: `d3f1fcc2a9601af7ca94b34650c4a5495386eea8`)

## Available Compute Options Discovered (Read-Only)

| Option | Status | OS / Arch | GPU / VRAM | System RAM | Isaac Sim 5.1.0 / Isaac Lab v2.3.2 | Notes |
|---|---|---|---|---|---|---|
| **Local Workstation** | Available | Windows 11 Home (`10.0.26300`, 64-bit) | RTX 5070 Laptop (`8,151 MiB`, driver `621.47`) | `15.21 GB` | Missing (no Docker) | Suitable for PyTorch `cu128` HCTT-256 tests (`<200 MiB` VRAM), **not** qualified for headless Isaac Sim 5.1.0 RGB-D collection. |
| **Modal Workspace (`sunilkumarchavhan9`)** | Authenticated (`modal 1.7.1`, `0` running apps) | Ubuntu 22.04 container (`Dockerfile.isaaclab23`) | Target: **L40S 48 GB** | Target: **>= 32 GB** | Pinned build spec exists (`Dockerfile.isaaclab23`) | Existing volumes confirmed: `horos-probe1-kit-cache` and `horos-probe1-sim-outputs` (created `2026-12-15`). **Paid provisioning NOT executed.** |
| **External SSH / Dedicated GPU Server** | Not configured | — | — | — | — | `ssh.exe` present; no configured remote host discovered. |

## Qualification Target (`Research-003/docker/Dockerfile.isaaclab23`)
- Base OS: `ubuntu:22.04` x86_64
- Python: `3.11.11` (SHA-256 verified source build)
- PyTorch: `torch==2.7.0`, `torchvision==0.22.0`, `torchaudio==2.7.0` (`cu128`)
- Isaac Sim: `isaacsim[all,extscache]==5.1.0`
- Isaac Lab: `v2.3.2` (commit `37ddf626871758333d6ed89cf64ad702aef127d0`)
- `franka_ros`: commit `ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`
- Driver requirement: `>= 580.65.06`, RTX 4090 (24 GB) or L40S (48 GB), `32 GB+` RAM

## Governance
- No paid GPU instance provisioned.
- No Modal apps built or launched.
- No cloud credits purchased.
