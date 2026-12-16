# HOROS PROBE-1 — Brev GPU Availability & Pricing

**Date:** 2026-12-16  
**Source:** Live `brev search gpu --wide --sort price` (`brev v0.6.337`)  
**Cloud Spend:** **`$0.00`**

---

## 1. Suitable RT-Capable GPU Candidates (Isaac Sim 5.1.0 / Isaac Lab 2.3.2)

*(Note: Cheapest T4/P4/A100/H100 instances are excluded because Isaac Sim 5.1.0 dual-RGB-D requires >= 16–24+ GB VRAM and RT cores; `runtime_preflight.py` explicitly rejects A100/H100.)*

| Instance Type | Provider | GPU | VRAM (GB) | vCPUs | RAM (GB) | Disk | Features | Boot | Hourly ($/hr) |
|---|---|---|---|---|---|---|---|---|---|
| `g6e.2xlarge` (**Recommended**) | `aws` | `L40S` (1x, CC 8.9) | `48` | `8` | `64` | `10GB-16TB` (`$0.12/GB/mo`) | `SRP` (Stoppable, Rebootable, Flex Ports) | `~7m` | **`$2.69`** |
| `g6e.xlarge` | `aws` | `L40S` (1x, CC 8.9) | `48` | `4` | `32` | `10GB-16TB` (`$0.12/GB/mo`) | `SRP` | `~7m` | `$2.23` |
| `l40s-48gb.1x` | `crusoe` | `L40S` (1x, CC 8.9) | `48` | `8` | `147` | `128GB` | `SP` (Stoppable, Flex Ports) | `~7m` | `$1.74` |
| `massedcompute_L40S` | `massedcompute:shadeform` | `L40S` (1x, CC 8.9) | `48` | `12` | `72` | `625GB` | `-` (Not stoppable) | `~6m30s` | `$1.18` |
| `g6.2xlarge` (24GB fallback) | `aws` | `L4` (1x, CC 8.9) | `24` | `8` | `32` | `10GB-16TB` (`$0.12/GB/mo`) | `SRP` | `~7m` | `$1.17` |
| `g2-standard-8:nvidia-l4:1` (24GB fallback) | `gcp` | `L4` (1x, CC 8.9) | `24` | `8` | `32` | `10GB-16TB` (`$0.15/GB/mo`) | `SP` | `~7m` | `$1.02` |

## 2. Dry-Run Verification
- `brev create horos-probe1-operation-a --type g6e.2xlarge --min-disk 150 --dry-run` -> returned **`g6e.2xlarge`** (zero resources created).

## 3. Recommended Selection & Expected Operation A Expenditure
- **Recommended:** **`g6e.2xlarge`** (`aws`, `L40S` 48 GB VRAM, 64 GB RAM, 8 vCPUs, `SRP` stoppable/rebootable, `$2.69/hr`, `--min-disk 150` -> ~$18/mo prorated at `$0.12/GB/mo` only while disk exists).
- **Expected Operation A Cost:** ~30–45 minutes total (7m boot + 15–20m `Dockerfile.isaaclab23` build + 3–5m 11-point qualification) = **`~$1.35 – $2.05`** (plus negligible prorated EBS disk while active).
