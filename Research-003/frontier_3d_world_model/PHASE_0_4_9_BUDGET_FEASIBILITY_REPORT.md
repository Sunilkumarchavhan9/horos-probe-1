# HOROS PROBE-1 — Phase 0.4.9 / 0.4.10 Budget & Wall-Clock Feasibility Report

**Date:** 2026-12-16  
**Authorization Status:** `PENDING_FOUNDER_AUTHORIZATION` (`ZERO` GPUs provisioned, `$0.00` spent)  
**Source of Truth in Code:** `Research-003/src/probe1_3d/phase0410_budget_guard.py` (`StageACBudgetConfig`)  
**Target Instance (Quoted 2026-12-16):** `aws` `g6e.2xlarge` (`1x NVIDIA L40S` 48 GB, 64 GB RAM, 8 vCPUs, `SRP`, `$2.69/hr` + `$0.12/GB/mo` disk). *Revalidate pricing before any eventual execution.*

---

## 1. Proposed Execution Limits (Supersedes Prior 45-Minute Proposal)

> **Supersession Notice:** The prior **45-minute** wall-clock proposal is **superseded** by the proposed **75-minute** configuration below. This 75-minute limit is a **proposed limit only**, NOT founder authorization to execute.

| Constraint | Proposed Limit |
|---|---|
| Maximum total spend | **`$5.00 USD`** (hard operational ceiling with `$0.25` safety margin) |
| Maximum wall-clock time | **`75 minutes`** (`4500s`, started **before** `brev create`) |
| Target instance / GPU | AWS `g6e.2xlarge` / NVIDIA L40S 48 GB |
| Target driver | R580 (`580.65.06 <= version < 581.0.0`) |
| Qualification mode | `physics_only` (Stages A–C only; Stage D / Operation A excluded) |

---

## 2. Time & Conservative Cost Model (`$2.69/hr` Compute + Disk)

- **Cold Stage A–C Setup + Physics-Only Run:** ~48–56 minutes (`~$2.15–$2.51` compute + `< $0.05` disk).
- **Full 75-Minute Ceiling:** `75 min` at `$2.69/hr` = **`~$3.36` compute** (+ `< $0.05` disk), remaining well below `$5.00 USD`.
- **Cost Monitoring Limitation:** Brev/AWS does not expose synchronous real-time per-second billing inside the runner. `StageACBudgetAndDeadlineGuard` therefore uses **conservative runtime-based estimation** and a hard operational stop, and **never** reports estimated cost as confirmed provider billing.
