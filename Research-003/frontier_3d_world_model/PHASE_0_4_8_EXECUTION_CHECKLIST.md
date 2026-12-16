# HOROS PROBE-1 — Phase 0.4.8 Execution & Artifact-Preservation Checklist

**Budget Ceiling (Physics-Only Proposal):** `$5.00 USD` | **Max Wall-Clock:** `45 minutes` | **Status:** `PENDING_FOUNDER_AUTHORIZATION`

---

## Pre-Execution Gate
- [x] `origin/main` includes PR #146, #147, #148 (`fcbb170`).
- [x] `brev ls` confirms `0` active instances.
- [x] R580 lower/upper bound gate (`580.65.06 <= driver < 581.0.0`) & `--physics-only` stop gate tested offline.
- [ ] Explicit founder authorization granted for **Stage A–C (`--physics-only`, <= $5.00 / <= 45 min)**.

## Stage A — Host-Only Verification (On Authorized Host)
- [ ] Verify `nvidia-smi` driver is in `[580.65.06, 581.0.0)` (if `595.x`/`620.x`, pin R580 and reboot first).
- [ ] Relocate `/var/lib/docker` and `/var/lib/containerd` to `/opt/dlami/nvme` if root free `< 100 GB`.
- [ ] Run `PYTHONPATH=Research-003/src python Research-003/scripts/brev_runtime_preflight.py --host-only --skip-vulkan --output-path /home/ubuntu/workspace/horos_artifacts/brev_host_preflight.json` -> require `READY_FOR_BREV_QUALIFICATION`.

## Stage B — Container Validation
- [ ] Build `Research-003/docker/Dockerfile.isaaclab23` with `--build-arg ACCEPT_EULA=Y --build-arg OMNI_KIT_ACCEPT_EULA=YES` (`TERM=xterm` already in Dockerfile).
- [ ] Run `vulkaninfo --summary` and `brev_runtime_preflight.py --no-docker` inside container -> require `READY_FOR_BREV_QUALIFICATION`.

## Stage C — Physics-Only Smoke Test (`--physics-only`)
- [ ] Run `run_phase03g_qualification.py --supervised --physics-only --job-id phase03g-r580-phys-01 --execute ...`.
- [ ] Verify checks `01`–`03`, `05`–`09`, `11` = `PASS`; `04` & `10` = `NOT_VERIFIED`.
- [ ] **If Stage C fails: STOP immediately. Do not run Stage D.**

## Stage D — Full Operation A (Separate Authorization Required)
- [ ] Only if Stage C passed AND founder explicitly authorizes Stage D within budget, run `run_phase03g_qualification.py --supervised --job-id phase03g-r580-qual-01 --execute ...`.

## Mandatory Artifact Preservation & Cleanup (Run on Both PASS and FAIL)
- [ ] Capture all logs, metadata, and reports in `/home/ubuntu/workspace/horos_artifacts`.
- [ ] Verify `phase03g_qualification_report.json` against `phase03g_qualification_report.manifest.json` (SHA-256).
- [ ] `brev copy` artifacts to local persistent storage and re-verify SHA-256 locally.
- [ ] Run `brev delete <instance>` and confirm `brev ls` shows `0` active instances.
