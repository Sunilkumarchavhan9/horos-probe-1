# HOROS PROBE-1 — Phase 0.4.15 Execution Readiness & Founder Billing Verification Report

**Date:** 2026-12-17  
**Branch:** `research/probe1-phase0-4-15-execution-readiness`  
**Base `main` Commit:** `87e65a0` (includes PR #157 `11d552bb0bae18913f45cbae4bec3b587d6bfde8` and PR #156 `87e65a0`)  
**Final Status:** **`READY_FOR_FOUNDER_BILLING_VERIFICATION_AND_EXPLICIT_EXECUTION_AUTHORIZATION`**  
**GPUs Provisioned / Cloud Spend:** `0` / `$0.00`

---

## 1. GitHub Baseline & CI Verification
- **PR #157 (Phase 0.4.14):** Verified **MERGED** at `11d552bb0bae18913f45cbae4bec3b587d6bfde8`.
- **Current `origin/main` HEAD:** `87e65a0` (PR #156 merged on top of `11d552b`).
- **GitHub Actions CI:** **3/3 required workflows passed** on both `11d552b` and `87e65a0` (`Research-003 CPU Unit & Schema Tests`, `Run HOROS PROBE-1 Regression Suite`, `Research-002 pytest`).

---

## 2. Execution Path Audit Summary (Read-Only)
Inspected `run_brev_r580_physics_only.py`, `run_phase03g_qualification.py`, `phase03g_qualification.py`, `phase0410_budget_guard.py`, `modal_sim_infra.py`, and `Dockerfile.isaaclab23`:
- All 5 `HumanApprovalGate` flags and `NvidiaEulaAcceptanceRecord` validation remain enforced fail-closed.
- `run_brev_r580_physics_only.py` defaults to `DRY_RUN_ONLY` (`gpu_provisioned: false`, `cloud_spend_usd: 0.0`).
- `validate_physics_only_qualification_report()` enforces `PASS` on all 8 required physics checks (`01`, `02`, `03`, `05`, `06`, `07`, `08`, `09`), permits only `04` and `10` to remain `NOT_VERIFIED`/`SKIPPED`, and requires detached SHA-256 manifest verification.
- `execute_stage_ac_with_guards()` starts the 75-minute (`4500s`) deadline **before** provisioning, guards all lifecycle commands with `run_command_with_deadline()`, protects pre-existing instances via `PreexistingInstanceError`, handles partial-provisioning cleanup via `planned_instance_name`, surfaces cleanup failures as `FAIL_CLEANUP_INCOMPLETE`, and excludes Stage D / Operation A.

---

## 3. Pricing & Budget Reconciliation

| Item | Value / Status | Notes |
|---|---|---|
| Provider / Instance / GPU | Brev / AWS `g6e.2xlarge` / NVIDIA L40S 48 GB | Stage A–C `physics_only` only |
| **Compute Pricing** | `$2.69/hr` (`$0.04483/min`) | Latest quote `2026-12-17T07:22:48Z` (`brev search gpu`) |
| **Disk Charges** | `$0.12/GB/mo` (`150 GB` -> `~$0.025/hr`) | `StageACBudgetConfig.min_disk_gb = 150` |
| **Storage / Other / Taxes** | `FOUNDER_VERIFICATION_REQUIRED` | Egress/taxes/snapshot fees not reported by CLI |
| **Estimated Runtime Expenditure** | `~$2.17–$2.53` (`48–56 min`) / `~$3.39` (`75 min`) | Local estimate only; **NOT** guaranteed final invoice |
| **Hard Operational Limits** | **`$5.00 USD` ceiling**, **`$0.25` safety margin**, **`75 min` deadline** | Enforced in `StageACBudgetConfig` |
| **Actual Provider Billing** | **`FOUNDER_VERIFICATION_REQUIRED`** | Confirm in Brev web console |

---

## 4. Founder Billing Verification Checklist (Manual Brev Web Console Check)

Please confirm each item in the Brev web console (`https://console.brev.dev`):
1. **Active Organization:** `sunil-b8ac62-90ry` (`org-3NSfwSUpdP5dmp9OsRCNZstX2HV`) — `FOUNDER_VERIFICATION_REQUIRED`
2. **Available Credits:** `FOUNDER_VERIFICATION_REQUIRED`
3. **Payment Method Validity:** `FOUNDER_VERIFICATION_REQUIRED`
4. **Actual L40S (`g6e.2xlarge`) Instance Rate:** `FOUNDER_VERIFICATION_REQUIRED` (CLI quoted `$2.69/hr` on `2026-12-17T07:22:48Z`)
5. **Disk Billing (`150 GB`):** `FOUNDER_VERIFICATION_REQUIRED` (CLI quoted `$0.12/GB/mo`)
6. **Taxes / Egress / Other Applicable Charges:** `FOUNDER_VERIFICATION_REQUIRED`
7. **Account Provisioning Eligibility for `g6e.2xlarge`:** `FOUNDER_VERIFICATION_REQUIRED`

---

## 5. `PROPOSED_COMMAND — NOT AUTHORIZED`

*(Verified against `run_brev_r580_physics_only.py` CLI parser; do NOT execute without explicit founder billing confirmation and authorization.)*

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

## 6. Dry-Run & Inventory Verification
- `python Research-003/scripts/run_brev_r580_physics_only.py`: **`DRY_RUN_ONLY`**, `authorization_status: PENDING_FOUNDER_AUTHORIZATION`, `gpu_provisioned: false`, `cloud_spend_usd: 0.0`.
- `brev ls`: `0` active instances in `sunil-b8ac62-90ry`.

---

## 7. Remaining Risks & Limitations
- Brev CLI (`v0.6.337`) cannot query billing balances, payment methods, or taxes; founder verification in the web console is mandatory.
- Local runtime cost estimation (`~$2.715/hr`) cannot guarantee Brev's final invoice if provider pricing changes mid-run or disk/egress fees apply.
- If the local parent process receives `SIGKILL` or loses power, manual `brev delete horos-probe1-r580-phys && brev ls` cleanup is required.
