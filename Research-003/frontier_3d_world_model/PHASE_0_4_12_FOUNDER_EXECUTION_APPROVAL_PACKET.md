# HOROS PROBE-1 — Phase 0.4.12 Founder Execution Approval Packet

**Date:** 2026-12-17  
**Authorization Status:** **`PENDING_FOUNDER_AUTHORIZATION`**  
**Scope:** First R580 Physics-Only Franka Peg-in-Hole Qualification (**Stages A–C ONLY**; **Stage D / Operation A is EXCLUDED** and requires separate founder authorization)  
**Active GPUs Provisioned:** `0` | **Phase 0.4.12 Cloud Spend:** `$0.00`

---

## 1. Verified Repository & CI State

- **Repository:** `Sunilkumarchavhan9/horos-probe-1`
- **Verified `origin/main` HEAD:** `55df756` (PR #153 merged Phase 0.4.11 readiness report `7b4487f` on top of Phase 0.4.10 `4fee735`).
- **GitHub Actions on `55df756`:** **3/3 workflows passed** (`Research-003 CPU Unit & Schema Tests`, `Research-002 pytest`, `Run HOROS PROBE-1 Regression Suite`).
- **Offline Verification on `55df756`:** `Research-003/tests` (`212 passed, 3 skipped`), `compileall` (passed), `Research-002/tests/test_exp3b_lr_schedule.py` (`5 passed`).
- **Pinned Software (Unchanged):** Python `3.11.11`, PyTorch `2.7.0+cu128`, Isaac Sim `5.1.0.0`, Isaac Lab `v2.3.2` (`0.54.2`, commit `37ddf626871758333d6ed89cf64ad702aef127d0`), `franka_ros` (`ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`).

---

## 2. Current Provider Quote & Account State (`2026-12-17T06:24:50Z`)

*(Verified via read-only `brev ls orgs`, `brev ls`, and `brev search gpu --wide --gpu-name L40S` at `2026-12-17T06:24:50Z`.)*

- **Active Org:** `sunil-b8ac62-90ry` (`org-3NSfwSUpdP5dmp9OsRCNZstX2HV`)
- **Active Instances (`brev ls`):** `No instances in org sunil-b8ac62-90ry` (`0` running GPUs)
- **Billing Credits / Payment Method:** **`FOUNDER_VERIFICATION_REQUIRED`** *(not verifiable via `brev v0.6.337` CLI; founder must confirm available credits / active payment method in the Brev web console before approving)*
- **Quoted Compute Rate (`aws` `g6e.2xlarge`):** **`$2.69/hr`** (`$0.04483/min`)
- **Quoted Disk Rate:** **`$0.12/GB/mo`** (`~$0.025/hr` for `150 GB`)

---

## 3. Target AWS `g6e.2xlarge` Configuration

| Parameter | Value |
|---|---|
| Provider / Instance Type | `aws` / `g6e.2xlarge` |
| GPU / VRAM | `1x NVIDIA L40S` / `48 GB` (`Capability 8.9`) |
| Host RAM / vCPUs / Arch | `64 GB` RAM / `8` vCPUs / `x86_64` |
| Disk / NVMe | `150 GB` root (`--min-disk 150`) + `/opt/dlami/nvme` ephemeral NVMe |
| Brev Lifecycle Features / Boot | `SRP` (Stoppable, **Rebootable**, Flex Ports) / `BOOT: 7m` |
| Required NVIDIA Driver Gate | `580.65.06 <= version < 581.0.0` (enforced fail-closed) |

---

## 4. Spending Limit & Wall-Clock Deadline

*(Single source of truth: `Research-003/src/probe1_3d/phase0410_budget_guard.py` — `StageACBudgetConfig`)*

| Constraint | Value | Notes |
|---|---|---|
| **Maximum Total Spend** | **`$5.00 USD`** | Hard operational ceiling (`$0.25` safety margin) |
| **Maximum Wall-Clock Time** | **`75 minutes` (`4500s`)** | Clock starts **before** `brev create`; covers boot, R580 install/reboot, NVMe setup, Docker build, physics-only test, artifact copy, and deletion |
| **Expected Runtime & Cost** | `48–56 min` / `~$2.17–$2.53` | Estimated runtime cost only (`~$3.39` max at 75 min); **NOT** confirmed provider billing |
| **Stage D / Operation A** | **EXCLUDED** | Requires passing SHA-256 verified Stage C report + separate founder approval |

---

## 5. Exact Stage A–C Execution Commands (DO NOT RUN WITHOUT APPROVAL)

### Step 0 — Local Gate & Pricing Check
```bash
PYTHONPATH=Research-003/src python Research-003/scripts/run_brev_r580_physics_only.py \
  --execute --hourly-rate-usd 2.69 --max-spend-usd 5.00 --max-wall-clock-minutes 75 \
  --accept-nvidia-eula --eula-accepted-at "<EULA_ACCEPTED_AT_UTC>" \
  --eula-source "founder_explicit_confirmation" \
  --approve-remote-image-build --approve-gpu-provisioning \
  --approve-paid-job-execution --approve-remote-artifact-write \
  --approver "<APPROVER_IDENTITY>"
```

### Step 1 — Provision Instance (75-Minute Clock Starts Here)
```bash
brev create horos-probe1-r580-phys --type g6e.2xlarge --min-disk 150 --rebootable
```

---

## 6. Driver Installation & Reboot Procedure (On Provisioned Host)

1. **Inspect current driver:** `nvidia-smi` and `mokutil --sb-state 2>/dev/null || true`. If already `580.65.06 <= driver < 581.0.0`, skip to Step 4.
2. **Narrow APT purge + R580 server-open install (Option A Primary):**
   ```bash
   sudo systemctl stop docker.socket docker containerd
   sudo apt-get purge -y \
     "nvidia-driver-*" "nvidia-dkms-*" "nvidia-kernel-common-*" "nvidia-kernel-source-*" \
     "nvidia-utils-*" "libnvidia-gl-*" "libnvidia-compute-*" "libnvidia-decode-*" \
     "libnvidia-encode-*" "libnvidia-cfg1-*" "xserver-xorg-video-nvidia-*"
   sudo apt-get autoremove -y
   sudo add-apt-repository -y restricted multiverse
   sudo apt-get update
   sudo apt-get install -y nvidia-driver-580-server-open nvidia-container-toolkit
   sudo apt-mark hold nvidia-driver-580-server-open nvidia-dkms-580-server-open nvidia-utils-580-server
   sudo nvidia-ctk runtime configure --runtime=docker --set-as-default
   sudo reboot
   ```
3. **Post-reboot verification:** Confirm `nvidia-smi` reports `580.65.06 <= driver < 581.0.0`, `lsmod | grep nvidia` shows `nvidia`, `nvidia_uvm`, `nvidia_modeset`, and `docker run --rm --gpus all ubuntu:22.04 nvidia-smi` succeeds.
4. **NVMe Docker/containerd setup + Stage A host-only preflight:**
   Move Docker `data-root` and `/var/lib/containerd` to `/opt/dlami/nvme`, clone repo (`main` at `55df756`), and run:
   ```bash
   PYTHONPATH=Research-003/src python Research-003/scripts/brev_runtime_preflight.py \
     --host-only --skip-vulkan \
     --persistent-dir /home/ubuntu/workspace/horos_artifacts \
     --output-path /home/ubuntu/workspace/horos_artifacts/brev_host_preflight.json
   ```
   Require `status == "READY_FOR_BREV_QUALIFICATION"`.

---

## 7. Physics-Only Franka Peg-in-Hole Qualification Procedure (Stages B–C)

```bash
# Stage B — Build pinned container + verify inside-container preflight & Vulkan
docker build --progress=plain -f Research-003/docker/Dockerfile.isaaclab23 \
  --build-arg ACCEPT_EULA=Y --build-arg OMNI_KIT_ACCEPT_EULA=YES \
  -t horos-probe1-isaaclab23:r580 .

docker run --rm --gpus all --ipc=host \
  -e PYTHONPATH=/workspace/horos-probe-1/Research-003/src \
  -v /home/ubuntu/workspace/horos-probe-1:/workspace/horos-probe-1 \
  -v /home/ubuntu/workspace/horos_artifacts:/vol/sim_outputs \
  horos-probe1-isaaclab23:r580 \
  bash -c "vulkaninfo --summary && python Research-003/scripts/brev_runtime_preflight.py --no-docker --isaaclab-repo /opt/IsaacLab --persistent-dir /vol/sim_outputs --output-path /vol/sim_outputs/brev_container_preflight.json"

# Stage C — Physics-only Franka peg-in-hole qualification (NO Operation A)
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
    --supervised --physics-only --provider nvidia_brev \
    --job-id phase03g-r580-phys-01 \
    --isaaclab-repo /opt/IsaacLab \
    --output-dir /vol/sim_outputs/smoke_test_reports \
    --execute --accept-nvidia-eula \
    --eula-accepted-at "<EULA_ACCEPTED_AT_UTC>" \
    --eula-source "founder_explicit_confirmation" \
    --approve-remote-image-build --approve-gpu-provisioning \
    --approve-paid-job-execution --approve-remote-artifact-write \
    --approver "<APPROVER_IDENTITY>"
```
Expected outcome: checks `01`–`03`, `05`–`09`, `11` = `PASS`; checks `04` and `10` = `NOT_VERIFIED`. **Stop immediately after Stage C.**

---

## 8. Artifact Preservation & Mandatory Instance Deletion

Always run on **both `PASS` and `FAIL`**:
```bash
brev copy horos-probe1-r580-phys:/home/ubuntu/workspace/horos_artifacts ./scratch/brev_r580_phys_artifacts
sha256sum ./scratch/brev_r580_phys_artifacts/smoke_test_reports/phase03g_qualification_report.json
brev delete horos-probe1-r580-phys
brev ls   # Must report: No instances in org sunil-b8ac62-90ry
```

---

## 9. Failure Recovery Procedures

- **Boot / SSH Loss:** Wait up to `10 min` from `brev create` (`BOOT: 7m`); run `brev refresh`. If unreachable, run `brev delete horos-probe1-r580-phys` and verify `brev ls`.
- **Driver Install Failure / R580 Mismatch:** If Option A fails or `nvidia-smi` is outside `[580.65.06, 581.0.0)`, attempt Option B (`NVIDIA-Linux-x86_64-580.65.06.run -m=kernel-open --dkms`) once **only** if `mokutil --sb-state` shows Secure Boot disabled and APT purge is clean; otherwise immediately `brev delete horos-probe1-r580-phys`.
- **Docker Build / Physics-Only Failure / Budget Timeout:** Copy available logs from `/home/ubuntu/workspace/horos_artifacts`, verify detached SHA-256 manifest, run `brev delete horos-probe1-r580-phys`, and confirm `brev ls` = 0.
- **Deletion Failure (`DELETE_FAILED`) or Local `SIGKILL`:** Manually run `brev delete horos-probe1-r580-phys` and terminate the instance in the Brev web console.

---

## 10. Founder Approval Requirements

Before any GPU is provisioned, the founder must explicitly confirm:
1. **Billing / Credits (`FOUNDER_VERIFICATION_REQUIRED`):** Confirm sufficient credits or active payment method in the Brev web console for org `sunil-b8ac62-90ry`.
2. **Stage A–C Execution Approval:** Explicitly authorize provisioning 1x `aws` `g6e.2xlarge` for **Stages A–C (`--physics-only`)** with **`$5.00 USD` max spend** and **`75-minute` max wall-clock**.
3. **NVIDIA Isaac Sim 5.1.0 EULA Confirmation:** Confirm approver identity and UTC timestamp for `--eula-accepted-at`.
4. **Stage D / Operation A Remains Excluded:** Separate authorization will only be requested after a verified Stage C pass.
