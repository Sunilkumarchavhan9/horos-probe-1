# HOROS PROBE-1 — AC.24 Full Regression & Live Diagnostic Readiness Report

**Date:** 2027-01-01  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch (verified):** `research/probe1-p23-live-isaac-qualification`  
**HEAD (verified):** `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Decision:** **`REGRESSION PASS — READY FOR OWNER AUTHORIZATION REVIEW`**  
**Mode:** Verification-only except creating this report (no source/test/config edits, no commits, no Modal/GPU/Isaac Sim launches)

## 1. Executive Summary
- Full `Research-003` regression suite completed after AC.23: **`621 passed, 8 skipped in 51.69s`** (`+3` passed over the prior `618 passed, 8 skipped` baseline; `0` failures).
- `phase23ac15_launch_gate.py` matches the exact owner-approved AC.23 conditional NGC semantics; all unrelated AC.15 gates and all 7 safety thresholds remain fail-closed (`None / REQUIRES_OWNER_APPROVAL`).
- `phase23p_single_episode_collector.py` remains byte-for-byte identical to baseline SHA-256 `889bcc1fae215171925c38b1e1eafe2207f5f392f02c148a2fbfd2bbdebddd60`.
- **Important distinction:** Software regression PASS does **not** prove live Isaac Sim 5.1.0 / L40S runtime behavior or grant launch authorization.

## 2. Verified Repository State & Diff Integrity
- **Staged diff:** empty.
- **Unstaged modified (3):**
  1. `Research-003/src/probe1_world_model/phase23ac15_launch_gate.py` (`+41 / -12` reported combined in `diff --stat` across AC.23 edits)
  2. `Research-003/tests/test_phase23ac15_launch_gate.py` (3 new conditional NGC tests; minor `git diff --check` note: blank line at EOF line 147)
  3. `Research-003/src/probe1_world_model/phase23p_single_episode_collector.py` (untouched; original 4 trailing spaces / blank line at EOF line 792; **`MATCHES_BASELINE: True`**)
- **Untracked paths preserved untouched:** `.venv-torch/`, `Research-003/experiments/`, `Research-003/reports/baseline_feasibility/`, `Research-003/reports/existing_work_audit/`, AC.19–AC.23 reports.

## 3. Full Regression Suite Results
- **Command:** `PYTHONPATH=Research-003/src;Research-003/tests .venv-torch/Scripts/python.exe -m pytest Research-003/tests -q`
- **Result:** **`621 passed, 8 skipped in 51.69s`** (`0 failed`, `0 xfailed`, exit code `0`).
- **Delta vs prior baseline (`618 passed, 8 skipped`):** **`+3` passed** (the 3 new test functions added in AC.23).
- **External actions triggered:** None (strictly CPU/offline).

## 4. Qualification Gates & Diagnostic Configuration Verified
- `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`, `owner_authorized=False`.
- All 7 owner-approval safety thresholds remain `None / REQUIRES_OWNER_APPROVAL`.
- Target diagnostic `phase23ac13-v21-telemetry-01`: `200` control steps (`100 Hz`), `1000` physics substeps (`500 Hz`), `L40S`, `Isaac Sim 5.1.0`, `max_duration_seconds=900`, `startup_timeout=300`, `retries=0`, `max_spend_usd=1.00` (**client-side estimate guard only**; `$0.5750` est. at `$2.30/hr`), training disabled, persistence disabled.

## 5. Final Owner Authorization Matrix
| Requirement | Current Evidence | Status | Owner Action | Blocking? |
|---|---|---|---|---|
| 1. NVIDIA Isaac Sim 5.1.0 EULA acceptance | `ACCEPT_EULA` / `OMNI_KIT_ACCEPT_EULA` unset | `NOT_ACCEPTED` | Accept at NVIDIA license page | **Yes** |
| 2. Timestamped EULA approval evidence | No signed `NvidiaEulaAcceptanceRecord` | `MISSING` | Supply `--approver` + `--eula-accepted-at` | **Yes** |
| 3. NGC credentials policy | Default unset → `secrets: []` | `RESOLVED (code)` | Confirm default disabled mode | No |
| 4. AC.15 conditional gate implementation | Verified + `621 passed, 8 skipped` | `PASS` | Review/commit when ready | No |
| 5. All 7 safety thresholds | All `None / REQUIRES_OWNER_APPROVAL` | `PENDING` | Required before dataset qualification | No (for diagnostic) |
| 6. Modal workspace & image ref | `sunilkumarchavhan9`; `im-wL9XuJayzChwRHFFcTmd43` | `NOT_VERIFIED` (read-only limit) | Authorize Path A (attempt) or Path B (rebuild) | **Yes** |
| 7. Startup timeout (`300 s`) | `min(300, timeout_seconds)` | `PASS (config)` | Approve | No |
| 8. Execution timeout (`900 s`) | Server-side enforced | `PASS (config)` | Approve | No |
| 9. Spending-risk approval (`$0.5750` est.) | Client-side guard only (`--max-spend-usd 1.00`) | `PENDING` | Approve risk + optional billing alert | **Yes** |
| 10. Path A: attempt existing image | `im-wL9XuJayzChwRHFFcTmd43` | `NOT_AUTHORIZED` | Explicit approval | **Yes** |
| 11. Path B: fresh rebuild fallback | `Dockerfile.isaaclab23` | `NOT_AUTHORIZED` | Separate approval only if Path A fails | Conditional |
| 12. Single-diagnostic execution auth | `owner_authorized=False`, `EXECUTION_AUTHORIZED=0` | `NOT_AUTHORIZED` | Explicit approval | **Yes** |
| 13. Training disabled | `TRAINING_PERMITTED=0` | `PASS` | Keep `0` | No |
| 14. Persistence disabled | `PERSISTENCE_ENABLED=0` | `PASS` | Keep `0` | No |

## 6. Proposed Diagnostic Invocation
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

## 7. Telemetry Checklist (Including `ep01` `496.85 N` Anomaly)
- Verify 500 Hz `force_matrix_w` (`1000` substep samples, world frame, `N`, per-filter vectors/norms), continuous peg orientation, post-step altitude, and `fk_vs_sim ≈ 0.0 m` (resolving historical `ep00` `0.3454 m` discrepancy).
- Classify historical `ep01` **`496.85 N`** peak (`step=212`, `sim=1065`, `recovery`, `+Z`, `tip_z=0.03542 m`) using live 500 Hz substep and per-filter data — do **not** treat the historical 100 Hz sample as validated ground truth.

## 8. Final Conclusion
**`REGRESSION PASS — READY FOR OWNER AUTHORIZATION REVIEW`**
