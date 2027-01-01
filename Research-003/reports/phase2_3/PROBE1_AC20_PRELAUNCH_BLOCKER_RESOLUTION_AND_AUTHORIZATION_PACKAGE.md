# HOROS PROBE-1 — AC.20 Pre-Launch Blocker Resolution & Authorization Package

**Date:** 2026-12-31  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**HEAD (verified):** `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Target Diagnostic:** `phase23ac13-v21-telemetry-01` (single 200-step diagnostic, Modal L40S)  
**Final Decision:** **`NO-GO — BOTH OWNER AND TECHNICAL BLOCKERS REMAIN`**  
**Execution Boundaries:** `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0` (read-only except this report; no source/config/gate edits, no commits, no Modal/GPU/Isaac Sim launches)

## 1. Executive Summary
All remaining pre-launch blockers have been narrowed to exact technical facts and concrete owner decisions. No source code, thresholds, or gates were modified.

| Blocker | Technical Findings | Owner Action | Resolved? | Evidence |
|---|---|---|---|---|
| Pinned Modal image `im-wL9XuJayzChwRHFFcTmd43` | Modal `1.7.1` exposes no standalone read-only image-existence check (`Image.hydrate()` throws `ExecutionError`, `logs --all` empty, `names list` empty). | Authorize testing `im-wL9XuJayzChwRHFFcTmd43` on first run, **or** authorize rebuild from `Dockerfile.isaaclab23`. | **No** (SDK read-only limit) | `dir(modal.Image)`, AC.17/AC.18 |
| NGC secret `horos-ngc-credentials` | `modal_sim_app.py:243-249,297` only loads it when `HOROS_USE_NGC_RUNTIME_SECRET=1` (defaults unset → `secrets: []`). AC.15 checks it unconditionally. | Choose: waive check for default path or create secret in workspace `sunilkumarchavhan9`. | **Technically explained** (policy pending) | `grep NGC_` across `Research-003/` |
| NVIDIA EULA (`5.1.0`) | `ACCEPT_EULA` / `OMNI_KIT_ACCEPT_EULA` unset; no signed `NvidiaEulaAcceptanceRecord`. | Accept Isaac Sim 5.1.0 EULA & supply timestamped evidence. | **No** | AC.16–AC.19 |
| Cloud spending protection | `max_spend_usd` is a **client-side estimate guard only** (`$2.30/hr` default; `900 s` = `$0.5750`, `3600 s` = `$2.3000`). Server-side protection is container `timeout` (`900 s` default) + `startup_timeout <= 300 s`. | Approve timeout/cost risk & configure optional Modal dashboard billing alert. | **Explained** (approval pending) | `modal_sim_infra.py:276-323` |
| Explicit owner authorization | `owner_authorized=False`, `EXECUTION_AUTHORIZED=0`. | Issue explicit authorization for the single 200-step diagnostic. | **No** | `phase23ac15_launch_gate.py` |

## 2. Repository State Verification
Verified branch `research/probe1-p23-live-isaac-qualification`, HEAD `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`. All 6 prior audit reports (`AC.19` + 5 existing-work audit reports) are present.

## 3. Modal Image Investigation (`im-wL9XuJayzChwRHFFcTmd43`)
- Installed Modal SDK `1.7.1` `modal.Image` public methods include `from_id`, `from_name`, `hydrate`, `logs`, `get_dashboard_url` — none can confirm an unnamed historical image ID without running/building an App.
- **Recommendation:** Attempt the single owner-authorized diagnostic with `im-wL9XuJayzChwRHFFcTmd43` first (zero rebuild cost if valid; fails fast if expired/missing). Only authorize a fresh `Dockerfile.isaaclab23` build if Modal rejects the ID at runtime.

## 4. NGC Credentials Discrepancy
- **Runtime:** Default diagnostic path (`HOROS_USE_NGC_RUNTIME_SECRET` unset) passes `secrets: []` and uses no `NGC_` env vars anywhere in `Research-003/src/` or `Research-003/scripts/`.
- **AC.15 gate:** `phase23ac15_launch_gate.py:165-179` checks `ngc_secret_confirmed` unconditionally.
- **Proposed minimal fix (NOT applied):** Only require `ngc_secret_confirmed` when `use_ngc_runtime_secret=True` (or `HOROS_USE_NGC_RUNTIME_SECRET=1`).

## 5. Cloud Spending Protection Analysis
- **Hard server-side per-job spend cap:** **None** in Modal SDK `1.7.1`.
- **Server-side runtime timeout (survives client disconnect):** `timeout = max_duration_seconds` (`900 s` default, max `3600 s`) and `startup_timeout = min(300, timeout_seconds)`.
- **Client-side estimate guard:** `max_spend_usd` rejects launches where `(max_duration_seconds / 3600) * 2.30 > max_spend_usd` (`900 s` → `$0.5750` estimate; `3600 s` → `$2.3000` estimate; **not** a guaranteed cap if rates/taxes/retries differ).
- **Monitoring/alerts:** Configure Modal workspace billing alerts in the Modal dashboard (owner action).
- **Recommended arrangement for 1 × 200-step diagnostic:** `--max-duration-seconds 900 --max-spend-usd 1.00`, `retries=0`, `max_containers=1`.

## 6. Exact Diagnostic Configuration Audit (`phase23ac13-v21-telemetry-01`)
- Episode: `p16_nominal_approach_v2_00` | Controller: `probe1_controller_v2_1` | Steps: `200` (`100 Hz`) | Physics: `1000` substeps (`500 Hz`, `5`/control step)
- Isaac Sim: `5.1.0` | GPU: `L40S` (`32768 MiB`) | Retries: `0` | Diagnostic-only: `true` | Persistence: `0` | Training: `0`
- Output schema: `probe1_p23p_single_episode_v1.1` (stdout JSON only; no writes to `/vol/sim_outputs/datasets/`).
- Timeout cancel: `fc.cancel(terminate_containers=True)` on deadline expiry.

## 7. Live Telemetry Validation Protocol (Post-Run Checklist)
1. **Contact telemetry:** `substep_contact_forces` has `5` entries per control step (`1000` total) from `force_matrix_w`, world frame, units `N`, `per_filter_vectors_n` + `per_filter_norms_n`, explicit `UNAVAILABLE` on missing data (zero fabricated zeros).
2. **Peg orientation:** `peg_root_quat_wxyz` unit-normalized, `peg_axis_z_world` & `peg_axis_error_rad` finite and continuous.
3. **Altitude:** `target_altitude_m` propagated from `compute_safe_action()`, `post_step_altitude_error_m = abs(post_step_peg_tip_z - target_altitude_m)`.
4. **FK vs Sim:** Confirm `fk_vs_sim ≈ 0.0 m` (matching `ep01`, resolving historical `ep00` `0.3454 m` discrepancy). Tolerance: `REQUIRES_OWNER_APPROVAL` for formal gating.
5. **Force anomaly (`ep01` `496.85 N` at `step=212`, `z=0.03542 m`):** Inspect 500 Hz per-substep and per-filter vectors around hole-rim contact (`z ≈ 0.035 m`) to classify single-substep rigid impact vs sustained/summed load.

## 8. Owner Action Checklist
1. Accept NVIDIA Isaac Sim 5.1.0 EULA and provide `--approver` + `--eula-accepted-at`.
2. Decide NGC secret policy (waive for default path vs create `horos-ngc-credentials`).
3. Approve diagnostic resources & spend risk (`1 × L40S`, `900 s` timeout, `$0.5750` est.).
4. Optionally approve a fresh `Dockerfile.isaaclab23` build if `im-wL9XuJayzChwRHFFcTmd43` fails at runtime.
5. Grant explicit separate owner authorization (`owner_authorized=True`, `execution_authorized=1`).

## 9. Engineering Action Checklist (After Owner Authorization)
- Run the single 200-step diagnostic with `retries=0`, no persistence, no training.
- Audit returned JSON against Section 7 checklist (especially 500 Hz `force_matrix_w`, FK-vs-sim, and rim-impact forces).
- Do **not** promote diagnostic output to a dataset or start training.

## 10. Proposed Launch Specification
**`PROPOSED — DO NOT EXECUTE WITHOUT EXPLICIT OWNER AUTHORIZATION`**
```powershell
& "$env:USERPROFILE\.venvs\horos-modal\Scripts\python.exe" Research-003/scripts/modal_sim_app.py `
  --execute `
  --job-id phase23ac13-v21-telemetry-01 `
  --job-kind phase23p_single_episode `
  --episode-id p16_nominal_approach_v2_00 `
  --controller-version probe1_controller_v2_1 `
  --diagnostic-mode `
  --max-control-steps 200 `
  --max-duration-seconds 900 `
  --max-spend-usd 1.00 `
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
