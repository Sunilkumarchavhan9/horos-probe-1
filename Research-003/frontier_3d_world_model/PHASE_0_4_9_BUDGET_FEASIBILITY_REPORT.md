# HOROS PROBE-1 — Phase 0.4.9 Budget & Wall-Clock Feasibility Report

**Date:** 2026-12-16  
**Proposed Limits (Unchanged):** `$5.00 USD` max spend | `45 minutes` max wall-clock  
**Target Instance (Live Brev Quote Verified `2026-12-16`):** `aws` `g6e.2xlarge` (`1x NVIDIA L40S` 48 GB, 64 GB RAM, 8 vCPUs, `SRP`, **`$2.69/hr`** = `$0.04483/min`, `$0.12/GB/mo` disk)

---

## 1. Complete Step-by-Step Time & Cost Model (`g6e.2xlarge`)

| Step | Activity | Realistic Duration | Expected Cost (`$2.69/hr`) | Basis |
|---|---|---|---|---|
| 1 | `brev create` + `7m` AWS boot + SSH ready | 8 min | `$0.36` | `brev search gpu` (`BOOT: 7m`) + prior `horos-probe1-operation-a` run |
| 2 | Initial `nvidia-smi` + narrow purge + R580 APT install + `nvidia-ctk` + `sudo reboot` + SSH reconnect | 8–10 min | `$0.40` | APT download/DKMS compile + AWS EC2 warm reboot |
| 3 | Relocate Docker/containerd to `/opt/dlami/nvme` + host-only preflight | 2 min | `$0.09` | Observed in `phase03g-brev-qual-01` |
| 4 | Cold `Dockerfile.isaaclab23` build (Python 3.11.11 source build + PyTorch + Isaac Sim 5.1.0 + Isaac Lab 2.3.2 + 13.7 GB layer export/unpack) | **25–30 min** | `$1.25` | Observed in `task-45633`/`45647` (cached step 8..14 alone took 20m; cold steps 1..7 add ~8m) |
| 5 | Container preflight + `vulkaninfo --summary` + `--physics-only` smoke test | 3–4 min | `$0.16` | Observed `task-45708` (28s) + `task-45713` (62s) |
| 6 | Artifact `brev copy` + SHA-256 verification + `brev delete` | 2 min | `$0.09` | Observed `task-45719` (47s) + `task-45727` (46s) |
| **Total** | **Complete Stage A–C (`--physics-only`)** | **48–56 min** | **`$2.35` compute + `< $0.05` disk** | **Under `$5.00 USD`, but EXCEEDS 45-min wall-clock limit** |

---

## 2. Feasibility Verdict

- **Dollar Budget (`$5.00 USD`):** **FEASIBLE** (`~$2.35` expected, leaving `~$2.65` margin; even 90 min on `g6e.2xlarge` is `$4.04`).
- **Wall-Clock Limit (`45 minutes`):** **NOT FEASIBLE FOR A COLD CONTAINER BUILD + R580 DRIVER INSTALL** without a high risk of hitting the hard 45-minute abort right during `Dockerfile.isaaclab23` unpacking or `--physics-only` execution.
- **Recommendation (Without Silently Increasing Limits):** Explicitly request founder authorization for a **75-minute wall-clock limit** (still under `$3.50` expected / `$5.00 USD` hard cap) for the first cold R580 `--physics-only` run.
