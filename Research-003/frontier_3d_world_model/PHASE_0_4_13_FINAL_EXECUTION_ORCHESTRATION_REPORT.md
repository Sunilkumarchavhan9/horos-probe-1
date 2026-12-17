# HOROS PROBE-1 — Phase 0.4.13 Final Execution Orchestration Report

**Date:** 2026-12-17  
**Branch:** `research/probe1-phase0-4-13-execution-orchestration`  
**Base `main` Commit:** `7250e5b84c4b1cb32e63255112ca37babd2c7ece` (PR #154 merged)  
**Final Decision Status:** **`READY_FOR_FOUNDER_AUTHORIZATION`**  
**Active GPUs Provisioned:** `0` | **Cloud Spend in Phase 0.4.13:** `$0.00`

---

## 1. Current Repository SHA & CI Status
- **`origin/main` HEAD:** `7250e5b84c4b1cb32e63255112ca37babd2c7ece` (PR #154 merged Phase 0.4.12 approval packet).
- **GitHub Actions on `7250e5b`:** **3/3 workflows passed** (`Research-002 pytest`, `Research-003 CPU Unit & Schema Tests`, `Run HOROS PROBE-1 Regression Suite`).

## 2. Brev Account Verification (`2026-12-17T07:22:48Z`)
- **CLI Authentication & Active Org:** Authenticated; active org `sunil-b8ac62-90ry` (`org-3NSfwSUpdP5dmp9OsRCNZstX2HV`).
- **Active Instance Inventory (`brev ls`):** `No instances in org sunil-b8ac62-90ry` (`0` running GPUs).
- **Available Credits / Payment Method:** **`FOUNDER_VERIFICATION_REQUIRED`** (`brev v0.6.337` CLI exposes no billing/credit query command; founder must verify in the Brev web console).

## 3. Current Pricing & Cost Calculation (`2026-12-17T07:22:48Z`)
- **Target Instance:** `aws` `g6e.2xlarge` (`1x NVIDIA L40S` 48 GB, `64 GB` RAM, `8` vCPUs, `SRP`, `BOOT: 7m`).
- **Compute Rate:** **`$2.69/hr`** (`$0.04483/min`) | **Disk Rate (`150 GB`):** **`$0.12/GB/mo`** (`~$0.025/hr`).
- **Combined Estimated Burn Rate:** `~$2.715/hr` -> `~$2.17–$2.53` expected (`48–56 min`), `~$3.39` at the `75-minute` ceiling. Fits within `$5.00 USD` hard ceiling + `$0.25` safety margin (`~$1.61` headroom). *Estimated runtime cost only; NOT confirmed provider billing.*

## 4. Budget Guard Integration Audit (Defect Found & Fixed)
- **Audit Defect Identified:** In Phase 0.4.10–0.4.12, `run_brev_r580_physics_only.py` validated CLI flags and printed `READY_FOR_STAGE_AC_PROVISIONING` without calling `execute_stage_ac_with_guards(...)` across the 13-step Stage A–C lifecycle.
- **Fix Implemented:** Wired `orchestrate_brev_stage_ac(...)` into `run_brev_r580_physics_only.py` so `--execute` runs all 13 steps (provisioning -> boot/SSH -> R580 driver check/install -> warm reboot -> SSH recovery/driver verify -> NVMe Docker/host preflight -> `Dockerfile.isaaclab23` build -> Vulkan/container preflight -> `--physics-only` simulation -> `brev copy` + SHA-256 verification -> `brev delete` + `brev ls` final verification) inside a single `execute_stage_ac_with_guards(...)` call under the `$5.00` ceiling and `75-minute` pre-provisioning deadline.
- **Offline Regression Tests:** Added `Research-003/tests/test_phase0413_orchestration.py` verifying full lifecycle + failure cleanup.

## 5. EULA & Founder Authorization Status
- **NVIDIA Isaac Sim 5.1.0 EULA:** Previously confirmed by founder (`SUNIL KUMAR CHAVHAN`, `2026-12-15T06:54:32Z`, `founder_explicit_confirmation`); `NvidiaEulaAcceptanceRecord.validate()` and `HumanApprovalGate` remain enforced fail-closed.
- **Execution Authorization:** **`PENDING_FOUNDER_AUTHORIZATION`** (dry-run default returns `DRY_RUN_ONLY`, `gpu_provisioned: false`, `$0.00`). Stage D / Operation A remains excluded.

## 6. Exact Validated Execution Command (DO NOT RUN WITHOUT FOUNDER APPROVAL)
```bash
PYTHONPATH=Research-003/src python Research-003/scripts/run_brev_r580_physics_only.py \
  --execute --hourly-rate-usd 2.69 --max-spend-usd 5.00 --max-wall-clock-minutes 75 \
  --instance-name horos-probe1-r580-phys --job-id phase03g-r580-phys-01 \
  --accept-nvidia-eula --eula-accepted-at "2026-12-15T06:54:32Z" \
  --eula-source "founder_explicit_confirmation" \
  --approve-remote-image-build --approve-gpu-provisioning \
  --approve-paid-job-execution --approve-remote-artifact-write \
  --approver "SUNIL KUMAR CHAVHAN"
```

## 7. Failure Recovery & Artifact Cleanup
- `execute_stage_ac_with_guards(...)` wraps all steps in `try ... finally` calling `cleanup_brev_instance_idempotent()` (`brev delete` + `brev ls`).
- If `SIGKILL` or workstation power loss interrupts the parent process, manually run `brev delete horos-probe1-r580-phys && brev ls` and verify in the Brev web console.

## 8. Remaining Blockers & GO / NO-GO Recommendation
1. **Explicit Founder Authorization** for the single `75-minute`, `$5.00 USD` max R580 `--physics-only` run (`Stage A–C`).
2. **Founder Billing Verification** in the Brev web console (`FOUNDER_VERIFICATION_REQUIRED`).
3. **Merge Phase 0.4.13 PR** (`orchestrate_brev_stage_ac` single-entrypoint fix) before live execution.

- **Recommendation:** **CONDITIONAL GO — `READY_FOR_FOUNDER_AUTHORIZATION`** once the founder confirms Brev billing credits and explicitly authorizes the run.
