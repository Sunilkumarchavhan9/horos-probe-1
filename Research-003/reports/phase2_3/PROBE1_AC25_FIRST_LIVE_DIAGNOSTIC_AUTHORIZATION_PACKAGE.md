# HOROS PROBE-1 — AC.25 First Live Diagnostic Authorization Package

**Date:** 2027-01-01  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch (verified):** `research/probe1-p23-live-isaac-qualification`  
**HEAD (verified):** `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Target Diagnostic:** `phase23ac13-v21-telemetry-01` (single 200-step diagnostic, `1,000` physics substeps, Modal `L40S`, Isaac Sim `5.1.0`)  
**Engineering Baseline:** AC.24 verified (**`621 passed, 8 skipped, 0 failed`**)  
**Launch Gate State:** **`NO-GO — OWNER AUTHORIZATION OR TECHNICAL PREREQUISITE MISSING`**  
**Package Decision:** **`READY FOR EXPLICIT OWNER EXECUTION AUTHORIZATION`**  
**Mode:** Preparation-only (no source/test/config edits, no commits, no Modal/GPU/Isaac Sim launches)

## 1. Baseline Verification
- Branch/HEAD verified unchanged (`4532c122dcd4a2d0227c2ad4be09c948efe4c31f`).
- AC.23 conditional NGC patch verified present; AC.24 full regression **`621 passed, 8 skipped in 51.69s`**.
- `phase23p_single_episode_collector.py` and all untracked artifacts preserved untouched.

## 2. NVIDIA EULA Acceptance Status
- **Status:** `NOT_ACCEPTED` (`ACCEPT_EULA: NOT_SET`, `OMNI_KIT_ACCEPT_EULA: NOT_SET`, no signed `NvidiaEulaAcceptanceRecord`).
- **Owner procedure:** Accept the NVIDIA Isaac Sim 5.1.0 / Omniverse License Agreement at https://docs.isaacsim.omniverse.nvidia.com/latest/common/license.html and supply:
  - `--accept-nvidia-eula`
  - `--approver <OWNER_IDENTITY>`
  - `--eula-accepted-at <ISO8601_UTC_TIMESTAMP>`

## 3. NGC Runtime Verification
- `HOROS_USE_NGC_RUNTIME_SECRET: NOT_SET` (default disabled path).
- `modal_sim_app.py:243-249,297` attaches `secrets: []`.
- AC.23-updated `phase23ac15_launch_gate.py` returns `ngc_secret_confirmed == "PASS"` when disabled and still fails closed when `"1"` or invalid.
- Zero credentials inspected, created, or exposed.

## 4. Modal Image Path A / Path B Decision
- **PATH A — Existing image (recommended first attempt):** `im-wL9XuJayzChwRHFFcTmd43` (documented across Smoke-10–26; cannot be verified read-only in Modal SDK `1.7.1`).
- **PATH B — Fresh image fallback:** If Modal rejects `im-wL9XuJayzChwRHFFcTmd43`, **STOP**. Obtain separate explicit owner authorization before rebuilding from `Research-003/docker/Dockerfile.isaaclab23`.

## 5. Compute & Spending Approval Requirements
- GPU: `1 × NVIDIA L40S` (`32768 MiB` RAM) | Simulator: `Isaac Sim 5.1.0`
- Steps: `200` control (`100 Hz`) / `1,000` physics substeps (`500 Hz`, `5`/step) | Retries: `0`
- Timeout: `--max-duration-seconds 900` (`startup_timeout = 300 s`, **server-side enforced** even if client disconnects)
- Client-side estimate guard: `--max-spend-usd 1.00` (`$0.5750` est. at `$2.30/hr`; **not** a hard server-side billing cap)
- Training: `TRAINING_PERMITTED=0` | Persistence: `PERSISTENCE_ENABLED=0`

## 6. Exact Proposed Invocation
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

## 7. Telemetry Success Criteria
- **Contact telemetry:** `force_matrix_w`, `1,000` substep samples (`5` per control step, `500 Hz`), world frame, units `N`, `per_filter_vectors_n` + `per_filter_norms_n`, explicit `UNAVAILABLE` on missing data (no zero fabrication).
- **Peg orientation:** continuous unit-normalized `peg_root_quat_wxyz`, `peg_axis_z_world`, `peg_axis_error_rad`.
- **Altitude:** post-step `post_step_altitude_error_m = abs(post_step_peg_tip_z - target_altitude_m)`.
- **Forward kinematics:** `fk_vs_sim ≈ 0.0 m` (resolving historical `ep00` `0.3454 m` discrepancy; formal tolerance `REQUIRES_OWNER_APPROVAL`).
- **Force anomaly (`ep01` `496.85 N` at `step=212`, `z=0.03542 m`):** classify using live 500 Hz per-substep and per-filter vectors; historical 100 Hz sample is **not** assumed ground truth.

## 8. Failure & Cleanup Procedure
- Zero retries (`retries=0`). On timeout expiry, `execute_modal_function_call()` invokes `fc.cancel(terminate_containers=True)`.
- No writes to `/vol/sim_outputs/datasets/`; diagnostic JSON returned via stdout only (`persisted=false`, `training_occurred=false`).

## 9. Explicit Owner Authorization Checklist
- [ ] 1. NVIDIA Isaac Sim 5.1.0 EULA accepted
- [ ] 2. Authentic `--approver` + `--eula-accepted-at` supplied
- [ ] 3. NGC credentials policy confirmed (default disabled / `secrets: []`)
- [ ] 4. Path A approved: attempt existing image `im-wL9XuJayzChwRHFFcTmd43`
- [ ] 5. Path B policy confirmed: stop and ask separately before any rebuild from `Dockerfile.isaaclab23`
- [ ] 6. `1 × L40S` resource approved
- [ ] 7. `900 s` timeout (`300 s` startup timeout) approved
- [ ] 8. Spending risk approved (`$0.5750` est.; client-side `--max-spend-usd 1.00` guard only)
- [ ] 9. Explicit authorization for **one** 200-step diagnostic (`--owner-authorized --execution-authorized 1`)
- [ ] 10. Diagnostic-only output & cleanup approved (`TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`)

*(All 7 qualification safety thresholds remain `None / REQUIRES_OWNER_APPROVAL` until dataset qualification.)*

## 10. Final Decision
**`READY FOR EXPLICIT OWNER EXECUTION AUTHORIZATION`** *(execution remains blocked until the owner completes the checklist above).*
