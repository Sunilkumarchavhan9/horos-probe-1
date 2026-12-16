# HOROS PROBE-1 — Phase 0.4.8 Host Availability Report

**Date:** 2026-12-16  
**Query Method:** Read-only `brev ls` and `brev search gpu --wide` (`ZERO` instances provisioned, `$0.00` spent)

---

## 1. Current Active Instances
- `brev ls`: **`No instances in org sunil-b8ac62-90ry`** (confirmed 0 active GPUs).

---

## 2. Available Brev GPU Catalog (>= 32 GiB RAM, RT-Capable Candidates)

| Instance Type | Provider | GPU | VRAM | Host RAM | vCPUs | Rate | Preinstalled Driver |
|---|---|---|---|---|---|---|---|
| `g6e.2xlarge` | `aws` | `1x L40S` | 48 GB | 64 GB | 8 | `$2.69/hr` | `NOT_VERIFIED` pre-boot (previously observed `595.112.13` on DLAMI) |
| `g6e.xlarge` | `aws` | `1x L40S` | 48 GB | 32 GB | 4 | `$2.23/hr` | `NOT_VERIFIED` pre-boot |
| `l40s-48gb.1x` | `crusoe` | `1x L40S` | 48 GB | 147 GB | 8 | `$1.74/hr` | `NOT_VERIFIED` pre-boot |
| `massedcompute_L40S` | `massedcompute:shadeform` | `1x L40S` | 48 GB | 72 GB | 12 | `$1.18/hr` | `NOT_VERIFIED` pre-boot |
| `g6.2xlarge` | `aws` | `1x L4` | 24 GB | 32 GB | 8 | `$1.17/hr` | `NOT_VERIFIED` pre-boot |
| `g2-standard-8:nvidia-l4:1` | `gcp` | `1x L4` | 24 GB | 32 GB | 8 | `$1.02/hr` | `NOT_VERIFIED` pre-boot |
| `excesssupply_RTX4090` | `excesssupply:shadeform` | `1x RTX 4090` | 24 GB | 70 GB | 12 | `$0.72/hr` | `NOT_VERIFIED` pre-boot |

---

## 3. Epistemic Summary
- **Verified Facts:** RT-capable GPU capacity (`L40S`, `L4`, `RTX 4090`) with `>= 32 GiB` RAM is listed in Brev's catalog.
- **Missing Information:** `brev search gpu` does **not** report the host NVIDIA driver version before provisioning. Prior empirical observation showed AWS `g6e.2xlarge` shipped `595.112.13` by default.
- **Gate:** Any newly provisioned instance MUST either boot with `580.65.06 <= driver < 581.0.0` or have R580 pinned/installed and rebooted before running `brev_runtime_preflight.py --host-only --skip-vulkan`.
