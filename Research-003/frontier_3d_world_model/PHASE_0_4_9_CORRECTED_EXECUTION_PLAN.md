# HOROS PROBE-1 — Phase 0.4.9 Corrected R580 Execution Plan

**Status:** `PENDING_FOUNDER_AUTHORIZATION` (`ZERO` GPUs provisioned, `$0.00` spent)  
**Scope:** Stages A–C (`--physics-only` smoke test) ONLY. Stage D (Operation A) requires separate founder authorization and a verified `--physics-only` report (`--physics-only-report` + `--approve-operation-a`).

---

## Step-by-Step Fail-Closed Procedure (Do Not Execute Without Approval)

1. **Pre-Provisioning Checks (Zero Cost):** Confirm `brev ls` = 0 active instances and `origin/main` CI green.
2. **GPU Instance Creation (Only After Explicit Founder Authorization):**
   `brev create horos-probe1-r580-phys --type g6e.2xlarge --min-disk 150 --rebootable`
3. **Initial Driver Inspection:** Run `nvidia-smi` and `mokutil --sb-state 2>/dev/null || true`. If already `580.65.06 <= driver < 581.0.0`, skip Step 4–5.
4. **R580 Installation (Option A Primary — Narrow Purge):**
   - `sudo systemctl stop docker.socket docker containerd`
   - Narrow purge (`nvidia-driver-*`, `nvidia-dkms-*`, `nvidia-kernel-*`, `nvidia-utils-*`, `libnvidia-gl-*`, `libnvidia-compute-*`, `libnvidia-decode-*`, `libnvidia-encode-*`, `libnvidia-cfg1-*`)
   - `sudo add-apt-repository -y restricted multiverse && sudo apt-get update`
   - `sudo apt-get install -y nvidia-driver-580-server-open nvidia-container-toolkit`
   - `sudo apt-mark hold nvidia-driver-580-server-open nvidia-dkms-580-server-open nvidia-utils-580-server`
   - `sudo nvidia-ctk runtime configure --runtime=docker --set-as-default`
5. **Reboot & Recovery:** `sudo reboot`. Wait for SSH; if `nvidia-smi` fails after reboot, attempt Option B (`580.65.06` `.run -m=kernel-open --dkms` if Secure Boot is off) or **immediately `brev delete`** and abort.
6. **Post-Reboot Driver Verification:** Confirm `nvidia-smi` shows `580.65.06 <= driver < 581.0.0` and `lsmod | grep nvidia` shows `nvidia`, `nvidia_uvm`, `nvidia_modeset`. **STOP & DELETE on mismatch.**
7. **Host Preflight + NVMe Setup:** Move Docker `data-root` and `/var/lib/containerd` to `/opt/dlami/nvme`; run `brev_runtime_preflight.py --host-only --skip-vulkan` -> require `READY_FOR_BREV_QUALIFICATION`. **STOP & DELETE on failure.**
8. **Docker & GPU Runtime Validation:** `docker run --rm --gpus all ubuntu:22.04 nvidia-smi`.
9. **Container Build & Validation:** `docker build -f Research-003/docker/Dockerfile.isaaclab23 --build-arg ACCEPT_EULA=Y --build-arg OMNI_KIT_ACCEPT_EULA=YES -t horos-probe1-isaaclab23:r580 .`, then run `vulkaninfo --summary` + `brev_runtime_preflight.py --no-docker` inside container -> require `READY_FOR_BREV_QUALIFICATION`.
10. **Physics-Only Smoke Test:** Run `run_phase03g_qualification.py --supervised --physics-only --provider nvidia_brev --job-id phase03g-r580-phys-01 --execute ...`. **STOP immediately on failure or budget violation.**
11. **Artifact Preservation & SHA-256 Verification:** `brev copy` `/home/ubuntu/workspace/horos_artifacts` locally and verify `phase03g_qualification_report.json` against `phase03g_qualification_report.manifest.json`.
12. **Mandatory Instance Deletion:** `brev delete horos-probe1-r580-phys` and verify `brev ls` shows `0` active instances (always executed on both `PASS` and `FAIL`).

**Separate Operation A Gate (Future, Only After Stage C `PASS` + Separate Founder Approval):**
Must pass `--physics-only-report <path> --approve-operation-a --provider nvidia_brev` to `run_phase03g_qualification.py`.
