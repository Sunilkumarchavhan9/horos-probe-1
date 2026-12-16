# HOROS PROBE-1 — Phase 0.4.9 / 0.4.10 Corrected R580 Execution Plan

**Status:** `PENDING_FOUNDER_AUTHORIZATION` (`ZERO` GPUs provisioned, `$0.00` spent)  
**Proposed Limits (Supersedes 45-Minute Proposal):** **`$5.00 USD` hard spend ceiling** | **`75-minute` (`4500s`) wall-clock deadline** (clock starts **before** `brev create`)  
**Scope:** Stages A–C (`--physics-only`) ONLY. Stage D / Operation A is **excluded** and requires a verified `--physics-only` report (`--physics-only-report` + `--approve-operation-a`) and separate founder authorization.

---

## Step-by-Step Guarded Execution Sequence (Do Not Execute Without Approval)

1. **Pre-Provisioning Checks:** Revalidate `brev search gpu` pricing (`--hourly-rate-usd`), confirm `brev ls` = 0 active instances, and verify `StageACBudgetAndDeadlineGuard` starts **before** provisioning.
2. **Provisioning (`brev create horos-probe1-r580-phys --type g6e.2xlarge --min-disk 150 --rebootable`):** Bounded by the 75-minute deadline; fail closed if instance name/ID is missing.
3. **Initial Driver Inspection & R580 Install/Reboot:** Narrow APT purge + `nvidia-driver-580-server-open` + `nvidia-container-toolkit` + `sudo reboot` (all elapsed time counts toward the 75-minute clock and `$5.00` budget).
4. **Post-Reboot Verification & Host Preflight:** Confirm `580.65.06 <= driver < 581.0.0`, relocate Docker/containerd to `/opt/dlami/nvme`, run `brev_runtime_preflight.py --host-only --skip-vulkan` -> `READY_FOR_BREV_QUALIFICATION`.
5. **Container Build & Physics-Only Smoke Test:** Check `guard.check_limits(...)` before `docker build` and before `run_phase03g_qualification.py --supervised --physics-only --provider nvidia_brev --execute ...`.
6. **Artifact Preservation & Idempotent Cleanup:** Always execute `brev copy`, verify SHA-256 manifest, run `cleanup_brev_instance_idempotent()`, and record timestamps, elapsed time, estimated accrued cost (marked as estimate, not confirmed billing), and cleanup outcome.

## Operator Procedure on Failures
- **Wall-Clock Timeout / `$5.00` Budget Violation:** Subprocess tree is killed immediately, `cleanup_brev_instance_idempotent()` deletes the instance and verifies `brev ls`, and execution stops.
- **Driver Mismatch / Failed Preflight / Failed Physics-Only:** Preserve logs if present, run `brev delete` immediately, verify `brev ls` = 0, and **do not** proceed to Stage D.
- **Failed Deletion (`DELETE_FAILED`):** Immediately run `brev delete <instance>` manually and confirm deletion in the Brev web console.
