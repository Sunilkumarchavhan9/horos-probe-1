# HOROS PROBE-1 — Phase 0.4.5 Next Execution Plan

**Date:** 2026-12-15  
**Base `main` Commit:** `eca46ba8e61d6d6e46acef0033f2549388db2f51`  
**Status:** `PENDING_FOUNDER_AUTHORIZATION` (`ZERO` paid jobs launched)

---

## 1. Epistemic Ledger

### Confirmed
- `Dockerfile.isaaclab23` builds cleanly with Python `3.11.11`, PyTorch `2.7.0+cu128`, Isaac Sim `5.1.0.0`, Isaac Lab `0.54.2` (`37ddf62`), `libxt6`, `libegl1`, `libglx-mesa0`, and `/etc/vulkan/icd.d/nvidia_icd.json`.
- On Modal L40S (`4.19.0-gvisor`, driver `620.70.10`), `CUDA`, `runtime_preflight`, and `gpu.foundation.plugin` Vulkan initialization succeed, but `createHydraEngine` crashes in `librtx.scenedb.plugin.so`.
- Out-of-process crash-safe supervision (`--supervised`), stale-report archival/rejection, detached SHA-256 manifests, and `--physics-only` fail-closed semantics are implemented and tested offline.

### Unknown / Unverified
- Whether `--physics-only` (`enable_cameras=False`, `sim.step(render=False)`) completes Stages 2–6 on Modal L40S without triggering `createHydraEngine`.
- Whether Isaac Sim `5.1.0` full 11/11 qualification (including RTX Hydra + dual `320x180` RGB-D) passes on a native Linux R580 (`580.65.06+`) L40S/L4/RTX 4090 host.

### Verifiable Offline (Already Passing)
- `Research-003` unit/schema/supervisor/diagnosis tests, `Research-002` HCTT-256 tests, Python `compileall`, and `modal_sim_app.py` dry-run.

### Requires Native GPU Host (Recommended Primary Path)
- Full 11-point Operation A (`phase03g_qualification`) with dual RGB-D cameras on Ubuntu 22.04 + native Linux kernel + R580 driver (`>= 580.65.06`), e.g., AWS EC2 `g6e`/`g6` or RunPod Secure Cloud.

### Requires Fresh Human Approval
- Any paid Modal `--physics-only` probe OR any native GPU host provisioning/execution, plus Operations B (`phase043_smoke_collection`) and C (`phase043_pilot_collection`).

---

## 2. Prepared Next Operation A Command (DO NOT EXECUTE WITHOUT APPROVAL)

### Option A — Native Linux Host Direct Qualification (Recommended)
Run `run_phase03g_qualification.py` under the crash-safe supervisor on a verified native Linux R580 GPU host:
```bash
PYTHONPATH=Research-003/src python Research-003/scripts/run_phase03g_qualification.py \
  --supervised \
  --job-id phase03g-native-qual-01 \
  --isaaclab-repo /opt/IsaacLab \
  --output-dir Research-003/experiments/phase0_3g_qualification \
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

### Option B — Modal Dry-Run Verification Command (Zero Cost)
```powershell
$env:PYTHONPATH = "Research-003/src"
python Research-003/scripts/modal_sim_app.py `
  --job-id phase03g-qual-04 `
  --job-kind phase03g_qualification `
  --max-duration-seconds 900 `
  --max-spend-usd 5.00
```
