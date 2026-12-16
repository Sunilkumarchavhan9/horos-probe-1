# HOROS PROBE-1 — Phase 0.4.5 GPU Provider Qualification Comparison

**Date Checked:** 2026-12-16  
**Target Baseline:** Ubuntu 22.04 x86_64, Python 3.11.11, Isaac Sim `5.1.0`, Isaac Lab `2.3.2` (`37ddf62`), **NVIDIA Production Driver R580 (`>= 580.65.06`, `< 590.00`)**, >= 32 GB host RAM (64 GB preferred), >= 16 GB VRAM (48 GB preferred).  
**Status:** Updated with empirical Brev `g6e.2xlarge` execution evidence (`ZERO` active GPU instances).

---

## 1. Provider Comparison Matrix

| Provider | Execution Model | Driver Control | Vulkan & Headless RTX | Isaac Sim 5.1.0 / Lab 2.3.2 Fit | GPU / VRAM / Host RAM | Persistent Storage & Crash Log Retention | Verified Pricing |
|---|---|---|---|---|---|---|---|
| **Modal (Tested)** | gVisor (`4.19.0-gvisor`) + `nvproxy` | Host-controlled (`620.70.10`, not user-pinnable) | Vulkan GPU Foundation starts; **crashed in `librtx.scenedb.plugin.so`** | Blocked on RTX RGB-D (`620.70.10` + `nvproxy`) | `L40S` 48 GB VRAM, 32–900 GiB RAM | `modal.Volume` persists reports/logs; `.dmp` lost on crash | L40S ~`$1.99/hr` (`$0.000553/s`) |
| **NVIDIA Brev / AWS `g6e.2xlarge` (Tested)** | Native AWS Linux VM (`6.8.0-1073-aws`, KVM/Nitro) | Default DLAMI ships **`595.112.13`** (user has `sudo` to downgrade/pin R580) | `Vulkan 1.3.204` verified; **crashed on `595.112.13` in `librtx.scenedb.plugin.so`** | Viable **only after pinning R580 (`580.65.06+`)** and moving `/var/lib/containerd` to `/opt/dlami/nvme` | `L40S` 48 GB VRAM, 62 GiB RAM, 8 vCPUs, 391 GB NVMe | Full local + persistent NVMe/EBS `.dmp` & logs | `$2.69/hr` + `$0.12/GB/mo` disk |
| **AWS EC2 Direct (`g6e` / `g6` / `g5`)** | Native Linux VM (KVM/Nitro) | **Full root control** (pin exact R580 `580.65.06+` + `nvidia-container-toolkit`) | Native `nvidia` kernel module + Vulkan + RTX | **Highest reproducibility** | `g6e` (`L40S` 48 GB), `g6` (`L4` 24 GB), `g5` (`A10G` 24 GB); 16–384 GB RAM | EBS gp3 + S3; full `/var/log` & `.dmp` retention | `g6` ~$0.98+/hr, `g5` ~$1.01+/hr, `g6e.2xlarge` ~$2.69/hr |
| **RunPod (Native Pod/VM)** | Native Linux Docker / VM | Host-dependent driver (must verify `580.xx` pre-run) | Native `nvidia` kernel module + Vulkan | **High** (only if R580 host selected) | `RTX 4090` 24 GB; `L40S` 48 GB; 32–128 GB RAM | Persistent Network Volumes; retains logs & `.dmp` | `RTX 4090` ~$0.34–$0.89/hr; `L40S` ~$0.79+/hr |
| **NVIDIA Cloud Partners (via Inception)** | Native Linux / NVIDIA-certified stack | NVIDIA-validated R580 enterprise drivers | **Officially validated** for Omniverse / Isaac Sim | **Optimal** (pending partner onboarding) | `L40S` 48 GB / `L40` | Partner-specific persistent block/object storage | Quote / Inception credit program dependent |

---

## 2. Recommendation

1. **Do NOT run Isaac Sim `5.1.0` RTX on unpinned `595.x` or `620.x` hosts:** Both `595.112.13` (Brev native Linux) and `620.70.10` (Modal gVisor) reproduced the identical `librtx.scenedb.plugin.so!carbOnPluginStartup+0x3b4de` `SIGSEGV`.
2. **Primary Path for Full 11/11 Operation A:** Use **AWS EC2 / Brev `g6e.2xlarge` (or `g6.2xlarge`) with an explicit R580 (`580.65.06`–`580.x`) driver pin** before running the container, with `/var/lib/containerd` on `/opt/dlami/nvme`.
3. **Modal Role:** Reserve Modal for **PyTorch dynamics training and CPU CI/eval** unless Modal supports pinning an R580 driver branch.
