# HOROS PROBE-1 — Phase 0.4.7 Execution-Readiness Report

**Date:** 2026-12-16  
**Branch:** `research/probe1-phase0-4-7-execution-readiness`  
**Base `main` Commit:** `836b22b`  
**Readiness Verdict:** **`READY_FOR_FOUNDER_AUTHORIZATION`** (`ZERO` active GPUs, `ZERO` credits spent in Phase 0.4.7)

---

## 1. PR & Merge Verification

| Phase | Branch | Commit | PR | Status | Merge Commit on `main` |
|---|---|---|---|---|---|
| Phase 0.4.5 | `research/probe1-phase0-4-5-runtime-diagnosis` | `bbd593f` | PR #146 | **MERGED** | `a626e02` |
| Phase 0.4.6 | `research/probe1-phase0-4-6-r580-runtime-prep` | `69d8404` | PR #147 | **MERGED** | `836b22b` |

GitHub Actions on `main` (`836b22b`): **3/3 workflows passed** (`Research-003 CPU Unit & Schema Tests`, `Run HOROS PROBE-1 Regression Suite`, `Research-002 pytest`).

---

## 2. R580 Driver & Native Linux Host Requirements

- **Required NVIDIA Driver Branch:** **R580 (`580.65.06` <= driver < `581.0.0`)**, e.g., `580.65.06`, `580.82.07`, or `580.105.08`. Enforced fail-closed by `runtime_preflight.py` (`REQUIRED_NVIDIA_DRIVER_BRANCH = 580`, `MIN_NVIDIA_DRIVER = (580, 65, 6)`) and `brev_runtime_preflight.py`.
- **Native Linux Host Baseline:**
  - OS / Arch: Ubuntu `22.04` `x86_64`, `glibc >= 2.35`, native Linux kernel (non-gVisor) with `nvidia` kernel module loaded
  - GPU: RT-capable `NVIDIA L40S` (48 GiB VRAM) or `RTX 4090` / `L4` (24 GiB VRAM); non-RT GPUs (`A100`, `H100`, etc.) rejected
  - Host RAM / Disk: `>= 32.0 GiB` RAM (64 GiB on `g6e.2xlarge`), `>= 50.0 GiB` free disk, with Docker `data-root` and `/var/lib/containerd` placed on `/opt/dlami/nvme`
  - Runtime Stack (pinned, unchanged): Python `3.11.11`, PyTorch `2.7.0+cu128`, `isaacsim==5.1.0.0`, `isaaclab==0.54.2` (`37ddf626871758333d6ed89cf64ad702aef127d0`), `franka_ros` (`ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`)
  - Driver Verification Gate: `run_phase03g_qualification.py` no longer passes `--/rtx/verifyDriverVersion/enabled=false` by default.

---

## 3. Pre-Provisioning Checklist

1. Confirm `brev ls` shows **0 active instances** (`horos-probe1-operation-a` confirmed absent/deleted).
2. Obtain explicit founder authorization for **1 `g6e.2xlarge` instance**, max wall-clock `45 min`, max spend `$5.00 USD`.
3. Immediately after provisioning, check `nvidia-smi` on the host; if the DLAMI ships `595.x` or `620.x`, pin/install `R580` (`>= 580.65.06`, `< 581.0.0`) and reboot before running Docker.
4. Relocate `/var/lib/docker` and `/var/lib/containerd` to `/opt/dlami/nvme` before building `Dockerfile.isaaclab23`.
5. Run host-only preflight (`brev_runtime_preflight.py --host-only --skip-vulkan`) and require `READY_FOR_BREV_QUALIFICATION`.
6. Build `Dockerfile.isaaclab23` (`ACCEPT_EULA=Y`, `OMNI_KIT_ACCEPT_EULA=YES`) and verify inside-container preflight + `vulkaninfo --summary` (`READY_FOR_BREV_QUALIFICATION`).

---

## 4. Prepared Smoke & Qualification Commands (DO NOT RUN WITHOUT APPROVAL)

### A. `--physics-only` Smoke Test (`phase03g-r580-phys-01`)
```bash
docker run --rm --gpus all --ipc=host \
  -e PYTHONPATH=/workspace/horos-probe-1/Research-003/src \
  -e XDG_CACHE_HOME=/vol/kit_cache/xdg_cache \
  -e OMNI_CACHE_DIR=/vol/kit_cache/omni_cache \
  -v /home/ubuntu/workspace/horos-probe-1:/workspace/horos-probe-1 \
  -v /home/ubuntu/workspace/horos_artifacts:/vol/sim_outputs \
  -v /home/ubuntu/workspace/horos_kit_cache:/vol/kit_cache \
  -v /home/ubuntu/workspace/horos_nv_cache:/root/.nv/ComputeCache \
  horos-probe1-isaaclab23:r580 \
  python Research-003/scripts/run_phase03g_qualification.py \
    --supervised --physics-only --job-id phase03g-r580-phys-01 \
    --isaaclab-repo /opt/IsaacLab --output-dir /vol/sim_outputs/smoke_test_reports \
    --execute --accept-nvidia-eula --eula-accepted-at "2026-12-15T06:54:32Z" \
    --eula-source "founder_explicit_confirmation" \
    --approve-remote-image-build --approve-gpu-provisioning \
    --approve-paid-job-execution --approve-remote-artifact-write \
    --approver "SUNIL KUMAR CHAVHAN"
```
Expected: Checks `01`–`03`, `05`–`09`, `11` pass; `04` and `10` report `NOT_VERIFIED` (fail-closed).

### B. Full 11-Point Operation A (`phase03g-r580-qual-01`)
Run the identical command **without `--physics-only`** and with `--job-id phase03g-r580-qual-01`. Require `overall_status: "PASS"` (11/11) and verified SHA-256 manifest.

---

## 5. Automatic Artifact Preservation & Cleanup Procedure

Always execute in a `finally` / post-run step regardless of `PASS` or `FAIL`:
1. `brev copy <instance>:/home/ubuntu/workspace/horos_artifacts <local_scratch_dir>`
2. Verify `phase03g_qualification_report.json` against `phase03g_qualification_report.manifest.json` (`sha256sum` / `Get-FileHash`).
3. `brev delete <instance>` and confirm `brev ls` shows 0 active instances.

---

## 6. Expected GPU Cost & Strict Runtime Budget

- **Target Instance:** Brev AWS `g6e.2xlarge` (`1x NVIDIA L40S` 48 GB, 64 GB RAM, 8 vCPUs) at **`$2.69/hr`** (`$0.0448/min`) + `$0.12/GB/mo` disk.
- **Expected Execution Breakdown:**
  - Host R580 driver setup + NVMe containerd config: ~5 min (`$0.22`)
  - `Dockerfile.isaaclab23` build: ~20 min (`$0.90`)
  - Inside-container preflight + `--physics-only` smoke: ~3 min (`$0.13`)
  - Full 11-point Operation A + artifact sync + teardown: ~7 min (`$0.31`)
  - **Expected Total:** **~35 minutes (~`$1.57` compute + `< $0.05` disk)**
- **Strict Runtime & Spend Cap:** **45 minutes max wall-clock (`2700s`) / `$5.00 USD` hard stop** (trigger immediate `brev delete` at 45 min or on any unrecoverable stage failure).

---

## 7. Local Verification Summary (Phase 0.4.7)

- `Research-003/tests`: **183 passed, 3 skipped**
- `Research-003` `compileall`: **Passed**
- `run_phase03g_qualification.py --physics-only` dry-run: **`BLOCKED_BY_APPROVAL` (`$0.00` spent, fail-closed)**
- `modal_sim_app.py` dry-run: **`DRY_RUN_ONLY` (`gpu_provisioned: false`, `credits_spent: 0.0`)**
- `Research-002` Exp3B regression (`test_exp3b_lr_schedule.py`): **5 passed**
- `brev ls`: **0 active instances**
