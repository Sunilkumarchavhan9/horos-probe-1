# HOROS PROBE-1 — Phase 0.3A GPU Deployment & Cost Analysis

**Governance:** Recommendations only. Zero cloud resources provisioned or purchased.

---

## 1. Deployment Option Comparison

| Option | GPU & VRAM | RAM / Storage | OS / Rendering / Isaac Sim 5.1 | Availability | Verified / Estimated Cost | Viable for Dual RGB-D? |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **Local Laptop** *(Current)* | RTX 4050 (`6141 MiB`) | RAM unverified / `217 GB` free | Windows 11 (unsupported by target stack; 6 GB VRAM too small) | Available now | \$0 | **No** |
| **Existing Linux Workstation** | None verified in repo/host | N/A | N/A | **Not available** | Unknown | **No** |
| **RunPod Secure Cloud — RTX 4090** | RTX 4090 (`24 GB` VRAM, Ada) | Configurable `>=32 GB` RAM, `>=100 GB` NVMe | Ubuntu 22.04, headless Vulkan/RTX ray-tracing | On-demand (per-sec billing) | **~\$0.89 / hr** *(RunPod Secure)*; Community ~\$0.34 / hr *(unverified SLA)* | **Yes (Recommended)** |
| **RunPod Secure Cloud — L40S** | L40S (`48 GB` VRAM, Ada) | `>=48–64 GB` RAM | Ubuntu 22.04, enterprise RT/rendering | On-demand | **~\$1.09 / hr** *(Secure)*; ~\$0.79 / hr *(Community)* | **Yes (High-headroom)** |
| **Lambda Labs / RunPod — A100 80 GB** | A100 (`80 GB` VRAM, Ampere) | `>=128 GB` RAM | Ubuntu 22.04 *(note: A100 lacks RT cores vs 4090/L40S for ray-traced RGB-D)* | On-demand | **~\$1.99 / hr** *(Lambda)*; **~\$1.39–\$2.09 / hr** *(RunPod Secure)* | **Yes (Compute), weaker RT** |

*(Pricing figures reflect observed 2025/2026 provider listings from web search and are subject to region/availability changes at provisioning time; storage/egress fees are additional.)*

## 2. Recommendation

1. **Primary Target (Smoke Test & Benchmark v0.1 Generation):** **RunPod Secure Cloud `RTX 4090 (24 GB)`** (~`\$0.89/hr`) or **`L40S (48 GB)`** (~`\$1.09/hr`) on Ubuntu 22.04 LTS with `>= 32 GB` RAM and `>= 100 GB` persistent volume. Ada Lovelace RT cores accelerate Isaac Sim 5.1 dual RGB-D rendering better than A100 at lower hourly cost.
2. **Minimum Viable Smoke-Test Session:** ~1–2 hours (~`\$1–\$3` compute) after explicit human approval to run `PROBE1_PHASE0_3A_SMOKE_TEST_PROTOCOL.md`.
