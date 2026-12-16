# HOROS PROBE-1 — Phase 0.4.11 Final Execution Readiness Report

**Date:** 2026-12-16 (UTC)  
**Branch:** `research/probe1-phase0-4-11-execution-readiness`  
**Base `main` Commit:** `4fee735c0f20dfbf8b6f1e1ab2c63720eac6c16d` (PR #152 merged)  
**Cloud Spend in Phase 0.4.11:** `$0.00` (`ZERO` GPUs provisioned)

---

### A. Executive Decision

**`READY_FOR_FOUNDER_AUTHORIZATION`**

All offline code, budget/wall-clock guards, authorization gates, R580 driver installation procedures, and local regression tests are verified and passing. **Live R580 execution itself (`580.65.06 <= driver < 581.0.0` + Isaac Sim `5.1.0` `--physics-only`) remains `NOT_VERIFIED` until founder authorization is granted.**

---

### B. Repository and CI Verification

- **Current `origin/main` HEAD:** `4fee735c0f20dfbf8b6f1e1ab2c63720eac6c16d` (PR #152 merged `df72e40` from Phase 0.4.10).
- **GitHub Actions on `4fee735`:** **3/3 workflows passed** (`Research-003 CPU Unit & Schema Tests`, `Run HOROS PROBE-1 Regression Suite`, `Research-002 pytest`).
- **Local Offline Verification (Phase 0.4.11):**
  - `Research-003/tests`: **212 passed, 3 skipped** (exit code `0`).
  - `python -m compileall -q Research-003/src Research-003/scripts`: **Passed** (exit code `0`).
  - `Research-002/tests/test_exp3b_lr_schedule.py`: **5 passed in 4.43s** (exit code `0`).
  - `run_brev_r580_physics_only.py` dry-run & authorization rejection checks: **Passed** (`DRY_RUN_ONLY` exit `0`, missing approval exit `1`, invalid EULA timestamp exit `1`).

---

### C. Brev Account and Provider Verification

*(Read-only check performed at `2026-12-16T19:38:59Z` via `brev ls orgs`, `brev ls`, and `brev search gpu --wide --gpu-name L40S`.)*

- **Brev Authentication & Active Org:** Authenticated; active org `sunil-b8ac62-90ry` (`org-3NSfwSUpdP5dmp9OsRCNZstX2HV`).
- **Active Instance Inventory:** `No instances in org sunil-b8ac62-90ry` (`0` running GPUs).
- **Target Instance Availability:** AWS `g6e.2xlarge` is **currently offered**:
  - **GPU / VRAM:** `1x NVIDIA L40S`, `48 GB` VRAM (`Capability 8.9`)
  - **Host RAM / vCPUs:** `64 GB` RAM, `8` vCPUs, `x86_64`
  - **Disk:** `10GB-16TB` configurable (`$0.12/GB/mo`), plus `391 GB` NVMe ephemeral observed on `/opt/dlami/nvme` in prior `g6e.2xlarge` boot
  - **Lifecycle Features & Boot:** `SRP` (Stoppable, **Rebootable**, Flex Ports), `BOOT: 7m`
  - **Quoted Compute Rate (`2026-12-16T19:38:59Z`):** **`$2.69/hr`** (`$0.04483/min`)
- **Account Credits / Payment Method:** **`NOT_VERIFIED`** via Brev CLI (no read-only billing/credit CLI subcommand exists in `brev v0.6.337`; verify in the Brev web dashboard before provisioning, though the account successfully provisioned `g6e.2xlarge` earlier on 2026-12-16).
- **Region:** **`NOT_VERIFIED`** (selected automatically by Brev AWS provider pool).

---

### D. R580 Driver Installation Readiness

- **Required Driver Range:** `580.65.06 <= version < 581.0.0` (enforced fail-closed by `runtime_preflight.py`, `brev_runtime_preflight.py`, and `phase048_r580_validation.py`).
- **Ubuntu 22.04 Package Availability:** `nvidia-driver-580-server-open` / `nvidia-driver-580-server` (`nvidia-graphics-drivers-580-server` in `restricted` + `multiverse`, `jammy-updates`/`jammy-security`) supports L40S Ada Lovelace on Ubuntu 22.04; `.run` fallback (`580.65.06` with `-m=kernel-open --dkms`) is documented if APT lacks an R580 candidate.
- **Narrowed Purge Safety:** Purges only `"nvidia-driver-*" "nvidia-dkms-*" "nvidia-kernel-common-*" "nvidia-kernel-source-*" "nvidia-utils-*" "libnvidia-gl-*" "libnvidia-compute-*" "libnvidia-decode-*" "libnvidia-encode-*" "libnvidia-cfg1-*" "xserver-xorg-video-nvidia-*"`, avoiding broad removal of `nvidia-container-toolkit` or CUDA/NCCL, and explicitly reinstalls/configures `nvidia-container-toolkit` (`nvidia-ctk runtime configure --runtime=docker --set-as-default`).
- **Reboot & NVMe Persistence:** `g6e.2xlarge` (`SRP`) supports `sudo reboot`; `/opt/dlami/nvme` persists across warm OS reboots (verified not across instance stop/start).
- **Remaining Unknown:** Exact `apt-cache policy` output on the freshly booted AWS DLAMI cannot be verified without booting an instance (`NOT_VERIFIED`).

---

### E. Execution Runner and Budget Safeguards

- **Verified in `phase0410_budget_guard.py` (`StageACBudgetAndDeadlineGuard` & `execute_stage_ac_with_guards`):**
  1. `start_before_provisioning()` starts the `75-minute` (`4500s`) deadline **before** `brev create`.
  2. Covers boot, R580 install/reboot, host preflight, Docker build, `--physics-only`, artifact copy, and cleanup.
  3. Enforces `$5.00 USD` hard ceiling with `$0.25` safety margin and validates `hourly_rate_usd` before provisioning.
  4. `run_command_with_deadline()` kills the entire subprocess tree (`os.killpg` / `taskkill /F /T`) on timeout or interruption.
  5. `try ... finally` triggers `cleanup_brev_instance_idempotent()` (`brev delete` + `brev ls` verification) on failures, exceptions, and `KeyboardInterrupt`, surfacing `DELETE_FAILED` explicitly.
  6. Marks all spend as `"Estimated runtime-based cost only; NOT confirmed provider billing."`
- **Honest Limitations:**
  - `run_brev_r580_physics_only.py` is currently a guarded CLI validation/dry-run entrypoint (`READY_FOR_STAGE_AC_PROVISIONING`, `gpu_provisioned: false`) rather than an unattended `brev create` launcher; live commands follow Section I under operator/agent supervision.
  - **SIGKILL / Power Loss:** If the local parent process receives `SIGKILL` (`kill -9`) or the workstation loses power/network, Python's `finally:` block cannot execute; manual `brev ls` + `brev delete` is required.

---

### F. Authorization Verification

- `AUTHORIZATION_STATUS = "PENDING_FOUNDER_AUTHORIZATION"` remains the default.
- `run_brev_r580_physics_only.py` without `--execute` outputs `DRY_RUN_ONLY` (`gpu_provisioned: false`, `cloud_spend_usd: 0.0`, exit `0`).
- Passing `--execute` without all 5 `HumanApprovalGate` flags or without a valid `NvidiaEulaAcceptanceRecord` exits `1` with `BLOCKED_BY_APPROVAL`.
- Stage D (Operation A) remains excluded and blocked in `run_phase03g_qualification.py` without `--physics-only-report` (SHA-256 manifest verified) and `--approve-operation-a`.

---

### G. Cost Model (Verified `2026-12-16T19:38:59Z` Quote)

- **Compute Rate:** `$2.69/hr` (`$0.04483/min`) | **Disk Rate (`150 GB`):** `$0.12/GB/mo` (`~$0.025/hr`)
- **Combined Estimated Burn Rate:** **`~$2.715/hr`** (`~$0.04525/min`)
- **Expected Cold Stage A–C (48–56 min):** **`~$2.17–$2.53`** estimated runtime cost (NOT confirmed billing).
- **Proposed 75-Minute Ceiling:** **`~$3.39`** estimated runtime cost — leaves `~$1.61` headroom under the **`$5.00 USD`** hard ceiling and satisfies the **`$0.25`** safety margin.

---

### H. Failure Recovery and Cleanup

- **Boot / SSH Loss:** Wait up to `10 min` from `brev create` (`BOOT: 7m`); if unreachable or `brev refresh` fails, run `brev delete <instance>` and verify `brev ls`.
- **Driver Install Failure / R580 Mismatch:** Fall back once to `NVIDIA-Linux-x86_64-580.65.06.run -m=kernel-open --dkms` (only if `mokutil --sb-state` shows Secure Boot disabled and APT purge is clean); if `nvidia-smi` still fails or driver is outside `[580.65.06, 581.0.0)`, immediately `brev delete <instance>`.
- **Docker Build / Physics-Only Failure / Budget Timeout:** Capture available logs under `/home/ubuntu/workspace/horos_artifacts`, `brev copy` locally, verify SHA-256 manifest, run `brev delete <instance>`, and confirm `brev ls` = 0.
- **Instance Deletion Failure (`DELETE_FAILED`):** Re-run `brev delete <instance>` manually and terminate directly in the Brev web console.

---

### I. Final Execution Command Sequence (DO NOT EXECUTE WITHOUT FOUNDER APPROVAL)

```bash
# 0. Pre-flight check (local): confirm 0 active instances and validate approval/pricing gate
PYTHONPATH=Research-003/src python Research-003/scripts/run_brev_r580_physics_only.py \
  --execute --hourly-rate-usd 2.69 --max-spend-usd 5.00 --max-wall-clock-minutes 75 \
  --accept-nvidia-eula --eula-accepted-at "<UTC>" --eula-source "founder_explicit_confirmation" \
  --approve-remote-image-build --approve-gpu-provisioning --approve-paid-job-execution \
  --approve-remote-artifact-write --approver "<APPROVER>"

# 1. Provision (ONLY after explicit founder authorization; 75-min clock starts here)
brev create horos-probe1-r580-phys --type g6e.2xlarge --min-disk 150 --rebootable

# 2. On instance: install/pin R580 if not in [580.65.06, 581.0.0), reboot, relocate Docker/containerd to /opt/dlami/nvme
# 3. On instance: host preflight
PYTHONPATH=Research-003/src python Research-003/scripts/brev_runtime_preflight.py \
  --host-only --skip-vulkan --output-path /home/ubuntu/workspace/horos_artifacts/brev_host_preflight.json

# 4. On instance: build image + inside-container preflight + physics-only smoke test
docker build -f Research-003/docker/Dockerfile.isaaclab23 --build-arg ACCEPT_EULA=Y --build-arg OMNI_KIT_ACCEPT_EULA=YES -t horos-probe1-isaaclab23:r580 .
docker run --rm --gpus all --ipc=host \
  -e PYTHONPATH=/workspace/horos-probe-1/Research-003/src \
  -e XDG_CACHE_HOME=/vol/kit_cache/xdg_cache -e OMNI_CACHE_DIR=/vol/kit_cache/omni_cache \
  -v /home/ubuntu/workspace/horos-probe-1:/workspace/horos-probe-1 \
  -v /home/ubuntu/workspace/horos_artifacts:/vol/sim_outputs \
  -v /home/ubuntu/workspace/horos_kit_cache:/vol/kit_cache \
  -v /home/ubuntu/workspace/horos_nv_cache:/root/.nv/ComputeCache \
  horos-probe1-isaaclab23:r580 \
  python Research-003/scripts/run_phase03g_qualification.py \
    --supervised --physics-only --provider nvidia_brev --job-id phase03g-r580-phys-01 \
    --isaaclab-repo /opt/IsaacLab --output-dir /vol/sim_outputs/smoke_test_reports \
    --execute --accept-nvidia-eula --eula-accepted-at "<UTC>" --eula-source "founder_explicit_confirmation" \
    --approve-remote-image-build --approve-gpu-provisioning --approve-paid-job-execution \
    --approve-remote-artifact-write --approver "<APPROVER>"

# 5. Mandatory cleanup (PASS or FAIL): copy artifacts, verify SHA-256, delete instance, verify brev ls = 0
brev copy horos-probe1-r580-phys:/home/ubuntu/workspace/horos_artifacts ./scratch/brev_r580_phys_artifacts
brev delete horos-probe1-r580-phys && brev ls
```

---

### J. Outstanding Blockers
1. **Explicit Founder Authorization** for the first `75-minute`, `$5.00 USD` max R580 `--physics-only` run (Stage A–C only).
2. **Brev Account Credit/Payment Verification** in the Brev web console (`NOT_VERIFIED` via CLI).
3. **Live R580 Driver & Isaac Sim `5.1.0` Validation** (`NOT_VERIFIED` until executed on a live host).
