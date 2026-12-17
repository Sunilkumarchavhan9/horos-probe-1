# HOROS PROBE-1 — Phase 0.4.16 Final Brev Preflight & First R580 GPU Run Report

**Date:** 2026-12-17  
**Branch:** `research/probe1-phase0-4-16-final-gpu-preflight`  
**Base `main` Commit:** `b6274a5433e4be53463fd7aaf064e70a8d154276` (PR #158 merged)  
**Final Recommendation:** **`GO_FOR_FOUNDER_EXECUTION_AUTHORIZATION`**  
**Active GPUs Provisioned / Cloud Spend:** `0` / `$0.00`

---

## 1. Repository SHA & CI Status
- **`origin/main` HEAD:** `b6274a5433e4be53463fd7aaf064e70a8d154276` (PR #158 merged Phase 0.4.15 readiness report `d228433`, preserving Phase 0.4.14 evidence/cleanup hardening).
- **GitHub Actions on `b6274a5`:** **3/3 workflows passed** (`Research-002 pytest`, `Run HOROS PROBE-1 Regression Suite`, `Research-003 CPU Unit & Schema Tests`).

---

## 2. Brev Organization & Credit Information
- **Active Org (CLI Verified `2026-12-17T10:35:19Z`):** `sunil-b8ac62-90ry` (`org-3NSfwSUpdP5dmp9OsRCNZstX2HV`).
- **Active Instance Inventory (`brev ls`):** `No instances in org sunil-b8ac62-90ry` (`0` active GPUs; `horos-probe1-r580-phys` is not occupied).
- **Available Credits:** **`$988.61 USD`** (founder-confirmed; provider-unverifiable via `brev v0.6.337` CLI because Brev CLI exposes no billing/credit query subcommand).
- **Credit Expiration, Payment-Method Requirement & AWS Applicability:** Provider-unverifiable via CLI (prior `g6e.2xlarge` provisioning on 2026-12-16 succeeded on this org). The `$988.61 USD` balance is **not** permission to exceed the `$5.00 USD` single-run ceiling.

---

## 3. Provider Pricing & Limitations (`2026-12-17T10:35:19Z`)
- **Compute (`aws` `g6e.2xlarge`, L40S 48 GB, 64 GB RAM, 8 vCPUs, `SRP`, `BOOT: 7m`):** **`$2.69/hr`** (`$0.044833/min`).
- **Disk (`150 GB`):** **`$0.12/GB/month`** (`$18.00/mo` = `$0.025/hr` over a 720-hour month).
- **Taxes / Egress / Snapshot Fees:** Provider-unverifiable via CLI.

---

## 4. Exact Cost Calculation (Compute + 150 GB Disk, `$2.715/hr` Combined)

| Duration | Compute (`$2.69/hr`) | 150 GB Disk (`$0.025/hr`) | Estimated Total | Margin vs. `$5.00` Cap |
|---|---:|---:|---:|---:|
| **48 minutes** (`0.8000 hr`) | `$2.1520` | `$0.0200` | **`$2.1720`** | `$2.8280` remaining |
| **56 minutes** (`0.9333 hr`) | `$2.5107` | `$0.0233` | **`$2.5340`** | `$2.4660` remaining |
| **75 minutes** (`1.2500 hr`) | `$3.3625` | `$0.0313` | **`$3.3938`** | `$1.6062` remaining |

*All figures are local runtime-based estimates only and are NOT confirmed provider billing. Hard operational cap remains `$5.00 USD` (`$0.25` safety margin), `75 minutes` (`4500s`).*

---

## 5. GPU Availability (`2026-12-17T10:35:19Z`)
- `brev search gpu --wide --gpu-name L40S`: `g6e.2xlarge` (`aws`, `1x L40S` 48 GB, `64 GB` RAM, `8` vCPUs, `SRP`, `$2.69/hr`) is listed.
- `brev create horos-probe1-r580-phys --type g6e.2xlarge --min-disk 150 --rebootable --dry-run`: returned `g6e.2xlarge` (exit `0`, `$0.00` spent).

---

## 6. Technical Readiness Findings & Remaining Risks
- **Verified Safeguards:** R580 narrow APT install + warm reboot + SSH recovery, Docker/containerd NVMe placement, pinned `Dockerfile.isaaclab23` (`Isaac Sim 5.1.0`, `Isaac Lab v2.3.2 @ 37ddf62`, `Python 3.11.11`), Vulkan validation, semantic `--physics-only` validator (`evaluate_physics_only_status` / `validate_physics_only_qualification_report`), SHA-256 detached manifest check, `PreexistingInstanceError` protection, partial-provisioning cleanup, and `DRY_RUN_ONLY` default (`run_brev_r580_physics_only.py` verified `gpu_provisioned: false`, `cloud_spend_usd: 0.0`).
- **Remaining Risks:** Live R580 driver availability/binding on the newly booted AWS DLAMI (`NOT_VERIFIED` pre-boot), live Isaac Sim `5.1.0` `--physics-only` behavior on R580, unqueryable Brev taxes/egress fees, and `SIGKILL`/power-loss requiring manual `brev delete horos-probe1-r580-phys && brev ls`.

---

## 7. Exact Proposed Execution Command (`NOT AUTHORIZED` — DO NOT RUN WITHOUT FOUNDER APPROVAL)
```bash
PYTHONPATH=Research-003/src python Research-003/scripts/run_brev_r580_physics_only.py \
  --execute \
  --instance-name horos-probe1-r580-phys \
  --job-id phase03g-r580-phys-01 \
  --hourly-rate-usd 2.69 \
  --max-spend-usd 5.00 \
  --max-wall-clock-minutes 75 \
  --local-artifact-dir ./scratch/brev_r580_phys_artifacts \
  --accept-nvidia-eula \
  --eula-accepted-at "2026-12-15T06:54:32Z" \
  --eula-source "founder_explicit_confirmation" \
  --approve-remote-image-build \
  --approve-gpu-provisioning \
  --approve-paid-job-execution \
  --approve-remote-artifact-write \
  --approver "SUNIL KUMAR CHAVHAN"
```

---

## 8. Final Recommendation
**`GO_FOR_FOUNDER_EXECUTION_AUTHORIZATION`** — Ready for explicit founder authorization to execute the single `$5.00 USD` / `75-minute` Stage A–C R580 `--physics-only` run (`Stage D / Operation A` remains excluded).
