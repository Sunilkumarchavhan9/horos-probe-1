# HOROS PROBE-1 — Phase 0.4.6 NVIDIA Brev Execution Plan

**Date:** 2026-12-15  
**Status:** `PENDING_FOUNDER_AUTHORIZATION` (`ZERO` instances provisioned, `ZERO` credits spent)

---

## 1. Execution Sequence (After Founder Approval)

1. **Provision Brev Instance (Founder Action):**
   - Select **Ubuntu 22.04 LTS**, **NVIDIA L40S (48 GB)** (or RT-capable `>= 24 GB` GPU), `>= 64 GB` RAM, `>= 150 GB` disk, with explicit budget/stop timer.
2. **Step 1 — Zero-Simulation Bare-Host Preflight:**
   ```bash
   PYTHONPATH=Research-003/src python3 Research-003/scripts/brev_runtime_preflight.py \
     --host-only \
     --persistent-dir /home/ubuntu/workspace/horos_artifacts \
     --output-path /home/ubuntu/workspace/horos_artifacts/brev_host_preflight.json
   ```
   - Verify `status == "READY_FOR_BREV_QUALIFICATION"`, `nvidia_kmod_loaded == true`, non-gVisor kernel, `nvidia_driver_version >= 580.65.06`, and `docker` + `nvidia` runtime present.
3. **Step 2 — Build `Dockerfile.isaaclab23` Locally on Brev Host:**
   - Pass explicit EULA build args only after founder confirmation:
     ```bash
     docker build \
       -f Research-003/docker/Dockerfile.isaaclab23 \
       --build-arg ACCEPT_EULA=Y \
       --build-arg OMNI_KIT_ACCEPT_EULA=YES \
       -t horos-probe1-isaaclab23:brev .
     ```
4. **Step 3 — Container Inside-Runtime Preflight:**
   ```bash
   docker run --rm --gpus all \
     -v "$(pwd)":/workspace/horos-probe-1 \
     -v /home/ubuntu/workspace/horos_artifacts:/vol/sim_outputs \
     horos-probe1-isaaclab23:brev \
     bash -c "PYTHONPATH=/workspace/horos-probe-1/Research-003/src python Research-003/scripts/brev_runtime_preflight.py --no-docker --persistent-dir /vol/sim_outputs"
   ```

---

## 2. Prepared Operation A Command on Brev (DO NOT EXECUTE WITHOUT AUTHORIZATION)

*(Replace `<EULA_ACCEPTED_AT_UTC>` and `<APPROVER_IDENTITY>` only after explicit founder authorization.)*

```bash
docker run --rm --gpus all \
  -e PYTHONPATH=/workspace/horos-probe-1/Research-003/src \
  -e XDG_CACHE_HOME=/vol/kit_cache/xdg_cache \
  -e OMNI_CACHE_DIR=/vol/kit_cache/omni_cache \
  -v "$(pwd)":/workspace/horos-probe-1 \
  -v /home/ubuntu/workspace/horos_artifacts:/vol/sim_outputs \
  -v /home/ubuntu/workspace/horos_kit_cache:/vol/kit_cache \
  horos-probe1-isaaclab23:brev \
  python Research-003/scripts/run_phase03g_qualification.py \
    --supervised \
    --job-id phase03g-brev-qual-01 \
    --isaaclab-repo /opt/IsaacLab \
    --output-dir /vol/sim_outputs/smoke_test_reports \
    --execute \
    --accept-nvidia-eula \
    --eula-accepted-at "<EULA_ACCEPTED_AT_UTC>" \
    --eula-source "founder_explicit_confirmation" \
    --approve-remote-image-build \
    --approve-gpu-provisioning \
    --approve-paid-job-execution \
    --approve-remote-artifact-write \
    --approver "<APPROVER_IDENTITY>"
```

## 3. Stop Rules
- Stop immediately if `brev_runtime_preflight.py` reports `BLOCKED`.
- Stop immediately if Operation A returns nonzero (`returncode != 0`); inspect `phase03g_qualification_report.json` and `phase03g-brev-qual-01_child.stderr.log` on `/home/ubuntu/workspace/horos_artifacts`.
- Do **not** proceed to Operation B (`phase043_smoke_collection`) or Operation C (`phase043_pilot_collection`) until Operation A achieves genuine `11/11 PASS` and receives separate founder approval.
