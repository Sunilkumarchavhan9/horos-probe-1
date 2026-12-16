# HOROS PROBE-1 — Phase 0.4.6 Reproducible R580 Native Linux Execution Plan

**Date:** 2026-12-16  
**Branch:** `research/probe1-phase0-4-6-r580-runtime-prep`  
**Base Commit:** `bbd593f`  
**Status:** `OFFLINE_PREPARATION_COMPLETE` (`ZERO` GPUs provisioned, `ZERO` cloud credits spent)

---

## 1. Offline Engineering Changes Implemented

1. **`TERM=xterm` Dockerfile Fix (`Research-003/docker/Dockerfile.isaaclab23`):**
   - Prepended `TERM=xterm` to `./isaaclab.sh --install` so `tabs 4` under `set -e` succeeds in non-interactive `docker build` (`TERM=dumb`) without altering any pinned Python `3.11.11`, PyTorch `2.7.0+cu128`, Isaac Sim `5.1.0`, Isaac Lab `37ddf626...`, or `franka_ros` `ddd2fffd...` versions.
2. **Removed Unconditional Driver Verification Bypass (`Research-003/scripts/run_phase03g_qualification.py`):**
   - Added `build_isaaclab_kit_args(*, allow_driver_bypass: bool = False) -> str` returning `""` by default (never passing `--/rtx/verifyDriverVersion/enabled=false` unless `--allow-unverified-driver-bypass` is explicitly supplied).
3. **Enforced NVIDIA R580 Driver Compatibility (`Research-003/src/probe1_3d/runtime_preflight.py`):**
   - Enforces `REQUIRED_NVIDIA_DRIVER_BRANCH = 580` alongside `MIN_NVIDIA_DRIVER = (580, 65, 6)`, rejecting both pre-R580 (`< 580.65.06`) and post-R580 (`595.112.13`, `620.70.10`) drivers in both `runtime_preflight.py` and `brev_runtime_preflight.py`.
4. **Headless RTX / Hydra & `--physics-only` Audit:**
   - Audited `isaaclab.python.headless.rendering.kit` launch path, `carb.windowing-glfw.plugin` headless warnings, `--ipc=host`, `.nv/ComputeCache` / `kit_cache` mounts, and `--physics-only` (`enable_cameras=False`, `sim.step(render=False)`, fail-closed `NOT_VERIFIED`).

---

## 2. Investigation of the Nine `Research-002/tests` Failures

The 9 failures observed when running the full `Research-002/tests` suite (`904 passed, 9 failed, 10 skipped`) are **all pre-existing local-environment/platform items unrelated to Research-003**:
1. **4 Experiment-2 local dirty-state checks** (`test_hctt256_exp2_auth_guard_hardening.py`, `test_hctt256_exp2_final_auth_audit.py` x2, `test_hctt256_exp2_integration_hardening.py`): fail because the local working tree has an uncommitted Experiment-2 authorization modification (`approval_status == 'APPROVED'` instead of `PENDING_HUMAN_APPROVAL`).
2. **5 Linux-oriented OS vault-isolation checks** (`test_p51_stage37b_evaluation_integration.py`, `test_p53_stage37c1_security_closure.py`, `test_p55_stage37c3_adversarial_validation.py`, `test_p56_stage37c4_cross_runtime_acceptance.py`, `test_p57_stage37c5_attestation_trust_closure.py`): fail on Windows because `apply_os_vault_isolation` / `/proc/1/root` checks behave differently under the local Windows user session.

---

## 3. Reproducible Next Native Linux GPU Qualification Plan (Awaiting Approval)

### Step A — Provision Native Ubuntu 22.04 GPU Host (`g6e.2xlarge` or `g6.2xlarge`)
1. Relocate Docker & containerd storage to NVMe (`/opt/dlami/nvme`) if root disk `< 100 GB` free.
2. **Pin/verify host NVIDIA R580 driver (`580.65.06` – `580.x`)** via `nvidia-smi` before building or running containers.
3. Run host-only preflight:
   ```bash
   PYTHONPATH=Research-003/src python Research-003/scripts/brev_runtime_preflight.py --host-only --skip-vulkan --output-path /home/ubuntu/workspace/horos_artifacts/brev_host_preflight.json
   ```
   Require `status: "READY_FOR_BREV_QUALIFICATION"`.

### Step B — Build Container & Verify Inside-Container Preflight
```bash
docker build -f Research-003/docker/Dockerfile.isaaclab23 --build-arg ACCEPT_EULA=Y --build-arg OMNI_KIT_ACCEPT_EULA=YES -t horos-probe1-isaaclab23:r580 .
docker run --rm --gpus all --ipc=host -e PYTHONPATH=/workspace/horos-probe-1/Research-003/src -v "$PWD:/workspace/horos-probe-1" -v /home/ubuntu/workspace/horos_artifacts:/vol/sim_outputs horos-probe1-isaaclab23:r580 bash -c "vulkaninfo --summary && python Research-003/scripts/brev_runtime_preflight.py --no-docker --isaaclab-repo /opt/IsaacLab --persistent-dir /vol/sim_outputs --output-path /vol/sim_outputs/brev_container_preflight.json"
```

### Step C — Physics-Only Smoke Test First (~2 min)
```bash
docker run --rm --gpus all --ipc=host \
  -e PYTHONPATH=/workspace/horos-probe-1/Research-003/src \
  -e XDG_CACHE_HOME=/vol/kit_cache/xdg_cache \
  -e OMNI_CACHE_DIR=/vol/kit_cache/omni_cache \
  -v "$PWD:/workspace/horos-probe-1" \
  -v /home/ubuntu/workspace/horos_artifacts:/vol/sim_outputs \
  -v /home/ubuntu/workspace/horos_kit_cache:/vol/kit_cache \
  -v /home/ubuntu/workspace/horos_nv_cache:/root/.nv/ComputeCache \
  horos-probe1-isaaclab23:r580 \
  python Research-003/scripts/run_phase03g_qualification.py \
    --supervised --physics-only --job-id phase03g-r580-phys-01 \
    --isaaclab-repo /opt/IsaacLab --output-dir /vol/sim_outputs/smoke_test_reports \
    --execute --accept-nvidia-eula --eula-accepted-at "<UTC>" \
    --eula-source "founder_explicit_confirmation" \
    --approve-remote-image-build --approve-gpu-provisioning \
    --approve-paid-job-execution --approve-remote-artifact-write \
    --approver "<APPROVER>"
```
Expected: Checks `01`–`03`, `05`–`09`, `11` pass; `04` and `10` report `NOT_VERIFIED` (fail-closed).

### Step D — Full 11-Point Operation A Qualification (~5 min)
Re-run the same command **without `--physics-only`** using `--job-id phase03g-r580-qual-01`. Require `overall_status: "PASS"` (11/11) and verified SHA-256 manifest, then immediately copy artifacts and terminate/delete the GPU instance.
