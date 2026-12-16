# HOROS PROBE-1 — Phase 0.4.8 / 0.4.10 Execution & Cleanup Checklist

**Proposed Limits (Supersedes 45-Minute Proposal):** `$5.00 USD` hard ceiling | `75 minutes` (`4500s`) wall-clock deadline | **Status:** `PENDING_FOUNDER_AUTHORIZATION`

---

## Pre-Execution Gate
- [x] `StageACBudgetConfig` enforces `$5.00 USD` + `75 minutes` (`4500s`) starting before provisioning.
- [x] `brev ls` confirms `0` active instances.
- [ ] Revalidate live Brev `g6e.2xlarge` pricing (`--hourly-rate-usd`) before execution.
- [ ] Explicit founder authorization granted for **Stage A–C (`--physics-only`, <= $5.00 / <= 75 min)**.

## Stage A–C — Guarded Physics-Only Execution (On Authorized Host)
- [ ] Start `StageACBudgetAndDeadlineGuard.start_before_provisioning()` before `brev create`.
- [ ] Verify `nvidia-smi` driver in `[580.65.06, 581.0.0)` (install/pin R580 + reboot if `595.x`/`620.x`).
- [ ] Relocate `/var/lib/docker` and `/var/lib/containerd` to `/opt/dlami/nvme`; pass `brev_runtime_preflight.py --host-only --skip-vulkan`.
- [ ] Build `Dockerfile.isaaclab23` (`ACCEPT_EULA=Y`, `OMNI_KIT_ACCEPT_EULA=YES`) and pass inside-container preflight + `vulkaninfo --summary`.
- [ ] Run `run_phase03g_qualification.py --supervised --physics-only --provider nvidia_brev --execute ...`.
- [ ] **If Stage C fails, times out, or hits budget limit: STOP immediately. Do not run Stage D.**

## Stage D — Full Operation A (Excluded; Separate Authorization Required)
- [ ] Requires verified Stage C report (`--physics-only-report` + `.manifest.json`) AND separate `--approve-operation-a` founder authorization.

## Mandatory Artifact Preservation & Idempotent Cleanup (Both PASS and FAIL)
- [ ] `brev copy` artifacts locally and verify `phase03g_qualification_report.json` against `.manifest.json` (SHA-256).
- [ ] Run `cleanup_brev_instance_idempotent()` (`brev delete` + `brev ls` verification) and record estimated cost + cleanup outcome.
