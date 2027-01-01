# HOROS PROBE-1 — AC.19 Owner Authorization & Live Diagnostic Final Qualification

**Date:** 2026-12-31  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch (verified):** `research/probe1-p23-live-isaac-qualification`  
**HEAD (verified):** `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Target Diagnostic:** `phase23ac13-v21-telemetry-01` (200-step single diagnostic, Modal L40S)  
**Final Decision:** **`NO-GO — BOTH OWNER ACTION AND TECHNICAL BLOCKERS`**  
**Mode:** STRICTLY READ-ONLY (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`, no source edits, no commits, no Modal/GPU/Isaac Sim launches)

## 1. Repository State Verification
- Branch matches `research/probe1-p23-live-isaac-qualification`; HEAD matches `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`.
- Working tree has untracked local paths only (`.venv-torch/`, `Research-003/experiments/`, `Research-003/reports/baseline_feasibility/`, `Research-003/reports/existing_work_audit/`).
- All 5 prior audit documents confirmed present in `Research-003/reports/existing_work_audit/`.

## 2. Seven Owner-Approval Safety Thresholds
Source: `Research-003/src/probe1_world_model/phase23ac8_qualification_spec.py` (`FullEpisodeQualificationSpec`, lines 56–69).

| Threshold Key | Configured Value | Proposed (Unapproved) | Unit | Gate | Mandatory for 200-step Diagnostic? | Status |
|---|---|---|---|---|---|---|
| `min_required_insertion_depth_m` | `None` | `0.0175` | `m` | `insertion_depth_gate` | No (needed for dataset qualification, not diagnostic completion) | `REQUIRES_OWNER_APPROVAL` |
| `approved_min_stable_insertion_frames` | `None` | `5` (unapproved default field) | `frames` | `insertion_stability_gate` | No | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_contact_force_n` | `None` | `25.0` | `N` | `contact_force_sustained_gate` | No | `REQUIRES_OWNER_APPROVAL` |
| `approved_sustained_force_min_duration_s` | `None` | `0.02` | `s` | `contact_force_sustained_gate` | No | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_peak_contact_force_n` | `None` | `50.0` | `N` | `contact_force_peak_gate` | No | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_force_impulse_ns` | `None` | `None` (no proposal) | `N*s` | `contact_force_impulse_gate` | No | `REQUIRES_OWNER_APPROVAL` |
| `max_allowed_altitude_error_m` / `approved_stage_altitude_error_limits_m` | `None` | `0.050` (scalar proposal) | `m` | `altitude_tracking_gate` | No | `REQUIRES_OWNER_APPROVAL` |

## 3. NVIDIA EULA & Execution Authorization
- **NVIDIA EULA:** `NOT_ACCEPTED` (hard prerequisite for Isaac Sim 5.1.0 container runtime; `ACCEPT_EULA` / `OMNI_KIT_ACCEPT_EULA` unset; no signed `NvidiaEulaAcceptanceRecord`).
- **Execution controls:** `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`, `owner_authorized=False`.
- **Isolation verified:** `modal_sim_app.py` rejects `output_dir` when `diagnostic_mode=True`; AC.15 launch command omits `--approve-remote-artifact-write`; `run_single_diagnostic_episode()` runs qualification against the default 400-step spec so a 200-step diagnostic can never qualify a dataset.

## 4. Diagnostic Configuration & Spend Guard Verification
- `Research-003/configs/phase23ac13_v21_telemetry_01.json`: `200` control steps (`100 Hz`), `1000` physics substeps (`500 Hz`, `5`/control step), Isaac Sim `5.1.0`, Modal `L40S`, `retries=0`, `diagnostic_mode=true`, `persistence_enabled=0`, `training_permitted=0`.
- **Spend guard (`modal_sim_infra.py:276,313-320,438-441`):** `max_spend_usd` is a **client-side estimate guard only** — Modal does not enforce a hard per-job spend cap server-side; timeout is enforced via `timeout_seconds` (`max_duration_seconds <= 3600 s`) + `fc.cancel(terminate_containers=True)`.

## 5. Modal & Runtime Readiness (Read-Only)
- Modal SDK **`1.7.1`** installed in `%USERPROFILE%\.venvs\horos-modal` (Python `3.12.10`).
- Active profile & workspace: **`sunilkumarchavhan9`** (verified read-only in AC.17).
- **Pinned image `im-wL9XuJayzChwRHFFcTmd43`:** **`NOT_VERIFIED`** (`hydrate()` unsupported, `image logs --all` returned none, `image names list` returned `[]`).
- **NGC secret `horos-ngc-credentials`:** missing in workspace, **proven not required** when `HOROS_USE_NGC_RUNTIME_SECRET` is unset (`modal_sim_app.py:243-249,297`).

## 6. Historical `ep01` Force Anomaly (`496.85 N`) & `ep00` FK Discrepancy
- **`ep01` peak contact force (`step=212`, `sim=1065`, `stage=recovery`):** `norm = 496.850 N`, `vec = [0.009, 0.035, 496.85]` at `tip_z = 0.03542 m` (`0.42 mm` above the `0.035 m` hole mouth rim). Next peaks: `step=239` (`52.165 N`, `tip_z=0.03502 m`) and `step=386` (`38.337 N`, `tip_z=0.03485 m`), all with `torque_saturation=False` and `velocity_limit_violation=False`.
  - **Assessment:** Appears consistent with an **unfiltered rigid-body vertical impact spike on the hole rim** (`+Z` normal) sampled at `100 Hz` — **cannot** be classified as validated ground truth without AC.12's `500 Hz` per-substep `force_matrix_w` and per-filter vectors.
- **`ep00` vs `ep01` FK:** `ep00` frame 0 recorded `[0.5, 0.0, 0.14890]` (causing `0.3454 m` mean / `0.5227 m` max FK mismatch); `ep01` frame 0 recorded `[0.33939, 0.00001, 0.19935]` (exact `0.0000 m` match with Python FK).

## 7. Final Go/No-Go Matrix
| Requirement | Evidence | Current Status | Blocking? | Required Action | Owner Approval Needed? |
|---|---|---|---|---|---|
| 7 owner-approval safety thresholds | `phase23ac8_qualification_spec.py:56-69` | `REQUIRES_OWNER_APPROVAL` (all 7 `None`) | No (diagnostic-only); **Yes** for dataset qualification | Approve thresholds before any dataset qualification | Yes |
| NVIDIA EULA acceptance | `ACCEPT_EULA`/`OMNI_KIT_ACCEPT_EULA` unset; no signed record | `NOT_ACCEPTED` | **Yes** | Accept Isaac Sim 5.1.0 EULA & supply timestamped record | Yes |
| Explicit execution authorization | `owner_authorized=False`, `EXECUTION_AUTHORIZED=0` | `NOT_AUTHORIZED` | **Yes** | Issue explicit single-diagnostic authorization | Yes |
| Modal SDK & workspace auth | AC.17 (`modal 1.7.1`, `sunilkumarchavhan9`) | `VERIFIED` | No | None | No |
| Pinned Modal image `im-wL9XuJayzChwRHFFcTmd43` | AC.17/AC.18 (`hydrate()`, `logs`, `names` empty) | `NOT_VERIFIED` | **Yes** (unverified live) | Confirm at first authorized App run or approve rebuild | Yes (if rebuild) |
| NGC secret `horos-ngc-credentials` | `modal_sim_app.py:243-249,297` (`secrets: []` by default) | `NOT_REQUIRED` (default path) | No (unless AC.15 gate kept strict) | Confirm waiving secret check or create secret | Yes (policy) |
| AC.13 diagnostic config | `phase23ac13_v21_telemetry_01.json` (hashes verified) | `PASS` | No | None | No |
| AC.12 telemetry contract | `probe1_p23p_single_episode_v1.1` (offline tested) | `PASS` (offline); live `NOT_VERIFIED` | No (pre-run) | Verify live during 200-step diagnostic | No |
| Spend guard | `modal_sim_infra.py:276,313-320,438-441` | `PASS` (client estimate + timeout cancel) | No | Pass `--max-spend-usd` & `--max-duration-seconds` | Yes (budget) |
| Persistence / training controls | `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, no `--approve-remote-artifact-write` | `PASS` | No | Keep disabled | No |

## 8. Proposed Command — **PROPOSED — DO NOT EXECUTE**
```powershell
& "$env:USERPROFILE\.venvs\horos-modal\Scripts\python.exe" Research-003/scripts/modal_sim_app.py `
  --execute `
  --job-id phase23ac13-v21-telemetry-01 `
  --job-kind phase23p_single_episode `
  --episode-id p16_nominal_approach_v2_00 `
  --controller-version probe1_controller_v2_1 `
  --diagnostic-mode `
  --max-control-steps 200 `
  --arm-b-manifest-path Research-003/reports/phase2_3/phase23ac_arm_b_manifest.json `
  --expected-arm-b-manifest-sha256 254766cdcff8668d02f0a45b3f34f7a7385fd7021702db6b5d768efd75907ca1 `
  --pinned-image-id im-wL9XuJayzChwRHFFcTmd43 `
  --accept-nvidia-eula `
  --approver <OWNER_IDENTITY> `
  --eula-accepted-at <ISO8601_UTC_TIMESTAMP> `
  --approve-existing-image-use `
  --approve-gpu-provisioning `
  --approve-paid-job-execution `
  --owner-authorized `
  --execution-authorized 1
```
