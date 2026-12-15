# HOROS PROBE-1 — Phase 0.4.5 GPU Provider Qualification Comparison

**Date Checked:** 2026-12-15  
**Target Baseline:** Ubuntu 22.04 x86_64, Python 3.11.11, Isaac Sim `5.1.0`, Isaac Lab `2.3.2` (`37ddf62`), NVIDIA Production Driver R580 (`>= 580.65.06`), >= 32 GB host RAM (64 GB preferred), >= 16 GB VRAM (48 GB preferred).  
**Status:** Evaluation only (`ZERO` infrastructure provisioned).

---

## 1. Provider Comparison Matrix

| Provider | Execution Model | Driver Control | Vulkan & Headless RTX | Isaac Sim 5.1.0 / Lab 2.3.2 Fit | GPU / VRAM / Host RAM | Persistent Storage & Crash Log Retention | Verified Pricing (2026-12-15) |
|---|---|---|---|---|---|---|---|
| **Modal (Current)** | gVisor (`4.19.0-gvisor`) + `nvproxy` | Host-controlled (`620.70.10`, not user-pinnable) | Vulkan GPU Foundation starts; **RTX Hydra crashed in `librtx.scenedb.plugin.so`** | Blocked on RTX RGB-D (`--physics-only` unverified) | `L40S` 48 GB VRAM, 32–900 GiB RAM | `modal.Volume` persists reports/logs; container breakpad `.dmp` lost on crash | L40S `$0.000553/s` (~`$1.99/hr`); per-second billing ([modal.com/pricing](https://modal.com/pricing)) |
| **AWS EC2 (`g6e` / `g6` / `g5`)** | Native Linux VM (KVM/Nitro) | **Full root control** (pin exact R580 `580.65.06+` + `nvidia-container-toolkit`) | Native `nvidia` kernel module + Vulkan + RTX | **Highest reproducibility** | `g6e` (`L40S` 48 GB), `g6` (`L4` 24 GB), `g5` (`A10G` 24 GB); 16–384 GB RAM | EBS gp3 + S3; full `/var/log` & breakpad `.dmp` retention | `g6` ~$0.98+/hr, `g5` ~$1.01+/hr; EBS ~$0.08/GB-mo; egress ~$0.09/GB |
| **RunPod (Native Pod/VM)** | Native Linux Docker / VM | Host-dependent driver (must verify `>= 580.65.06` pre-run) | Native `nvidia` kernel module + Vulkan | **High** (if R580 host selected) | `RTX 4090` 24 GB; `L40S` 48 GB; 32–128 GB RAM | Persistent Network Volumes; retains logs & `.dmp` | `RTX 4090` ~$0.34–$0.89/hr; `L40S` ~$0.79+/hr |
| **Lambda GPU Cloud** | Native Ubuntu Linux VM / Bare Metal | Native Ubuntu NVIDIA stack (verify exact driver) | Native `nvidia` kernel module + Vulkan | **High** (avoid non-RT A100/H100) | `L40S` 48 GB (where available); 64+ GB RAM | Persistent filesystems; unmetered egress | `L40S` ~$1.29–$2.25/hr |
| **NVIDIA Cloud Partners (via Inception)** | Native Linux / NVIDIA-certified stack | NVIDIA-validated R580 enterprise drivers | **Officially validated** for Omniverse / Isaac Sim | **Optimal** (pending partner onboarding) | `L40S` 48 GB / `L40` | Partner-specific persistent block/object storage | Quote / Inception credit program dependent |

---

## 2. Recommendation

1. **Primary Provider for Full Isaac Sim 5.1.0 RTX RGB-D:** **AWS EC2 (`g6e.xlarge` L40S 48 GB or `g6.2xlarge` L4 24 GB) with Ubuntu 22.04 + pinned NVIDIA R580 driver (`580.65.06+`) + `nvidia-container-toolkit`** — gives deterministic kernel/driver control, persistent EBS crash diagnostics, and eliminates gVisor `nvproxy` / `620.70.10` unknowns.
2. **Fallback Low-Cost Provider:** **RunPod Secure Cloud (`RTX 4090` 24 GB or `L40S` 48 GB)** after running `runtime_preflight.py` to verify host driver `>= 580.65.06` and native Linux kernel (not gVisor).
3. **Modal Role Going Forward:** Keep Modal for **PyTorch dynamics training, CPU CI/eval, and optional `--physics-only` diagnostics** unless Modal/NVIDIA resolve the `librtx.scenedb.plugin.so` crash on `4.19.0-gvisor` + `620.70.10`.
