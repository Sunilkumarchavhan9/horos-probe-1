# HOROS PROBE-1 — Phase 0.3A GPU Deployment & Cost Analysis

**Governance:** Recommendations only. Zero cloud resources provisioned or purchased.  
**Pricing Disclaimer:** All cloud hourly figures below are **estimates** from public 2025/2026 provider listings, **not** verified vendor quotes. Actual pricing, region availability, and storage/egress fees must be confirmed at provisioning time.

---

## 1. Deployment Option Comparison

| Option | GPU & VRAM | RT Cores (Isaac Sim 5.1 Req.) | OS / Availability | Estimated Hourly Cost *(Unverified)* | Viable for Isaac Sim 5.1 RGB-D? |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **Local Laptop** *(Current)* | RTX 4050 (`6141 MiB`) | Yes (6 GB < 16 GiB min) | Windows 11 (available now) | \$0 | **No** |
| **Existing Linux Workstation** | None verified | N/A | Not available | Unknown | **No** |
| **RunPod Secure Cloud — RTX 4090** | RTX 4090 (`24 GB`, Ada) | **Yes** | Ubuntu 22.04 (on-demand) | ~\$0.89 / hr est. *(Community ~\$0.34/hr)* | **Yes (Recommended)** |
| **RunPod Secure Cloud — L40S** | L40S (`48 GB`, Ada) | **Yes** | Ubuntu 22.04 (on-demand) | ~\$1.09 / hr est. *(Community ~\$0.79/hr)* | **Yes (High-headroom)** |
| **A100 (40/80 GB) / H100 (80 GB)** | A100 / H100 | **No (No RT cores)** | Ubuntu 22.04 (on-demand) | ~\$1.39–\$2.09 / hr est. (A100) | **No — Unsuitable** *(Isaac Sim 5.1 excludes non-RT GPUs)* |

## 2. Recommendation

1. **Primary Target:** **RTX 4090 (`24 GB` VRAM, Ada)** or **L40S (`48 GB` VRAM, Ada)** on Ubuntu `22.04` LTS with `>= 32 GB` RAM and `>= 50 GB` free NVMe (`100 GB+` recommended).
2. **Unsuitable Targets:** **A100** and **H100** lack RT cores and are explicitly excluded by NVIDIA Isaac Sim 5.1.0 hardware requirements for RTX RGB-D rendering.
