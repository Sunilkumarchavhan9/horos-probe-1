# HOROS PROBE-1 — Phase 0.3C Preparation Report

**Status:** `PREPARATION_COMPLETE_PENDING_APPROVAL`
**Base `main` Commit:** `c457f163c5e14a75ecd15bb6abbe99f60d3e8273` (PR #118 merged)
**Governance:** Zero NVIDIA EULA acceptance, zero remote image builds, zero GPU provisioning, zero paid execution, and zero dataset generation performed.

---

## 1. Local Workstation Readiness Report

| Check | Observed Value | Isaac Sim 5.1.0 / Modal Readiness |
|---|---|---|
| CPU | `AMD Ryzen 7 7445HS w/ Radeon 740M Graphics` (`AMD64`, `12` logical cores) | Adequate for local CPU dev/tests |
| System RAM | `15.27 GiB` total (`3.64 GiB` available) | **INSUFFICIENT** for local Isaac Sim (requires `>= 32 GiB`) |
| GPU / VRAM | `NVIDIA GeForce RTX 4050 Laptop GPU`, `6141 MiB` total (`4886 MiB` free) | **INSUFFICIENT** for local Isaac Sim (requires `>= 16 GiB`, `24 GiB+` target) |
| Driver / CUDA | NVIDIA driver `617.42`, CUDA UMD `13.4` | Driver meets version floor, but local VRAM/OS cannot run stack |
| Disk (`C:`) | `447.40 GiB` total, `225.01 GiB` free | Adequate for local repo & artifacts |
| Python | `3.12.10` (Windows) | **MISMATCH** for Isaac Sim 5.1.0 (requires Linux `Ubuntu 22.04` + Python `3.11.11`) |
| Docker | Not installed (`docker` command not found) | Cannot build/run Linux container locally; Modal remote builder required |
| Modal CLI / Auth | `modal` package not installed (`No module named modal`); `~/.modal.toml` absent | **BLOCKER** until operator installs `modal` and authenticates |

**Conclusion:** This workstation is suitable for CPU development and pytest verification only; live Isaac Sim execution must run remotely on Modal (`L40S`).

---

## 2. Repository Integrity Report

- `git fetch origin` completed cleanly.
- `main` fast-forwarded cleanly (`87bd8862` -> `c457f163c5e14a75ecd15bb6abbe99f60d3e8273`), matching `origin/main`.
- `git merge-base --is-ancestor c457f163c5e14a75ecd15bb6abbe99f60d3e8273 origin/main` exited `0` (verified).
- Pre-existing local `Research-002/` modified/untracked experiment checkpoints and reports were preserved untouched.

---

## 3. Live Runtime Blocker Report

During the Phase 0.3C readiness audit of `Dockerfile.isaaclab23`, `modal_sim_infra.py`, `modal_sim_app.py`, `isaac_live_scene.py`, `run_phase03b_smoke_test.py`, and `PROBE1_PHASE0_3B1_LIVE_QUALIFICATION_PLAN.md`, the following blockers were identified:

1. **Fixed in this branch (`modal_sim_app.py`):**
   - `sim_image` previously built `Dockerfile.isaaclab23` without copying `Research-003/` into `/workspace/horos-probe-1/Research-003`, which would cause `run_phase03b_smoke_test.py` to fail with `No such file or directory` inside the Modal container. Fixed via `.add_local_dir(...)`.
   - `XDG_CACHE_HOME` and `OMNI_CACHE_DIR` were not pointed to `/vol/kit_cache`, so Omniverse shader caches would not persist across runs. Fixed via `.env(...)`.
2. **Remaining Blockers Requiring Human Action / Approval:**
   - **Modal CLI & Authentication:** Operator must install `modal` and authenticate (`modal token new`).
   - **Explicit Human Approvals:** Separate approvals required for remote image build, NVIDIA EULA acceptance, L40S provisioning, paid execution, and remote artifact writes.
   - **Unverified Modal Graphics Runtime:** CUDA availability on Modal L40S does not guarantee Vulkan/RTX headless RGB-D rendering works; live smoke-test verification is required.
   - **Unimplemented Sensors:** `wrench_6d` (6-axis wrist force/torque) and `tactile_sensor` (64-taxel TacSL) remain `NOT_IMPLEMENTED` in `isaac_live_scene.py` and `run_phase03b_smoke_test.py`.

---

## 4. Cost-Controlled Qualification Execution Plan

- **Target Worker:** Modal `L40S` (`48 GiB` VRAM), `32768 MiB` (`32 GiB`) container RAM, `3600 s` max timeout (initial qualification run expected to complete in `5–15 min` including first-time Kit shader cache warmup).
- **Estimated Modal Cost:**
  - Modal L40S base rate: `~$1.95–$1.99/hr` (`~$0.000542–$0.000553/s`), plus `~$0.007992/GiB-hr` for `32 GiB` RAM (`~$0.256/hr`) and CPU (`~$0.04716/core-hr`).
  - **Estimated initial 5–15 minute smoke run:** `~$0.20–$0.60` (per-second billing; cold image build billed separately at CPU/builder rates on first build).
- **Storage & Retention:**
  - `horos-probe1-sim-outputs` mounted at `/vol/sim_outputs`; smoke-test reports isolated under `/vol/sim_outputs/smoke_test_reports` (separate from `/vol/sim_outputs/datasets`).
  - `horos-probe1-kit-cache` mounted at `/vol/kit_cache` to retain Omniverse/Kit shader caches and avoid repeated recompilation cost.
  - Smoke-test reports retained for audit; zero trajectory datasets written (`task_trajectories_recorded == 0`).
- **Failure & Timeout Handling:**
  - `run_phase03b_smoke_test.py` fails closed at Stage 0 (`runtime_preflight`) before launching Omniverse, guarantees `simulation_app.close()` in `finally:`, and `modal_sim_app.py` calls `sim_outputs_volume.commit()` and `kit_cache_volume.commit()` after execution.

---

## 5. Exact Commands for the Next Approved Stage

**Step A (One-time local setup by operator — outside agent):**
```powershell
pip install modal
modal token new
```

**Step B (Offline dry-run verification — zero cost, zero GPU):**
```powershell
$env:PYTHONPATH = "Research-003/src"
python Research-003/scripts/modal_sim_app.py --job-id phase03c-smoke-dryrun
```

**Step C (Live L40S qualification — ONLY after explicit human approvals & NVIDIA EULA acceptance):**
```powershell
$env:PYTHONPATH = "Research-003/src"
python Research-003/scripts/modal_sim_app.py `
  --job-id phase03c-smoke-live-01 `
  --execute `
  --accept-nvidia-eula `
  --approve-remote-image-build `
  --approve-gpu-provisioning `
  --approve-paid-job-execution `
  --approve-remote-artifact-write `
  --approver "SUNIL KUMAR CHAVHAN"
```
