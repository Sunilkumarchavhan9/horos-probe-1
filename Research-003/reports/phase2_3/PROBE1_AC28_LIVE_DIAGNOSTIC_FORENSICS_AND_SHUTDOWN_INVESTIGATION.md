# HOROS PROBE-1 — AC.28 Live Diagnostic Forensics & Shutdown Investigation

**Date:** 2027-01-01  
**Job ID:** `phase23ac13-v21-telemetry-01` (`fc-01MB7Z4CWCFH0GAAX63GBJ406K`, `task-3652`)  
**Branch / HEAD:** `research/probe1-p23-live-isaac-qualification` / `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Final Conclusion:** **`DIAGNOSTIC EVIDENCE VERIFIED — SHUTDOWN ISSUE UNDERSTOOD`**  
**Mode:** Strictly read-only except creating this report (no source/config/gate edits, no commits, no Modal/GPU/Isaac Sim launches)

## 1. Executive Summary
| Investigation | Evidence | Finding | Status | Next Action |
|---|---|---|---|---|
| **Modal cleanup** | `modal container list` + `modal app list` | `0` active containers; app `ap-nXG66og6seo8H8lZ3jmXKP` **`stopped`**, `Tasks: 0` (created `12:01 IST`, stopped `12:02 IST`) | **VERIFIED CLEAN** | None |
| **Shutdown timeout** | `phase21_episode_collector.py:1126`, `shutdown_info` | Isaac Sim `stop()`/`close()` timed out at `15.007 s` (`stop_duration_seconds=null`, `close_duration_seconds=null`) after all 200 steps finished | **ROOT CAUSE FOUND** | Add `"SHUTDOWN_INCOMPLETE"` to `shutdown_honestly_classified` or use `--allow-forced-exit` after clean save |
| **Payload integrity** | `task-3652.log` (`STDOUT_BYTES=20000`) | Summary + `payload_sha256` (`0ee54742...`) captured; raw `telemetry_frames` **not** returned (persistence disabled & stdout truncated) | **SUMMARY ONLY** | Enable owner-approved non-dataset diagnostic artifact retrieval for next run |
| **Zero-force result** | `SCENE_POST_MEAS`: `peg_tip_z = 0.050765 m` | Peg stopped **`15.765 mm` above** the `0.035 m` rim; `0.0 N` is physically consistent with no contact, **not** proof of sensor response under load | **NO-CONTACT CONSISTENT** | Run controlled contact diagnostic reaching `z ≈ 0.035 m` |
| **Physical attachment & pose** | `SCENE_PRE_MEAS` / `SCENE_POST_MEAS` | Rigid mount intact (`pos_err = 9.10e-8 m`, `rot_err = 0.000691 rad`), `hole_center_discrepancy = 0.0 m`, `peg_pointing_down = true` | **PASS** | None |

## 2. Modal Resource Cleanup Verification (Read-Only)
- `modal container list` → **empty** (`0` active containers).
- `modal app list` → `ap-nXG66og6seo8H8lZ3jmXKP` (`horos-probe1-sim-infra`), **`State: stopped`**, **`Tasks: 0`**, Created `2027-01-01 12:01 IST`, Stopped `2027-01-01 12:02 IST`.
- No GPU or container remained running or billing. Recorded cost (`~$0.0339 USD` for `53 s` at `$2.30/hr`) is an **estimate** (not a final invoice line item).

## 3. `SHUTDOWN_INCOMPLETE` Root-Cause Analysis
- **Source lines:**
  - `phase21_episode_collector.py:1126`: timed out after `self.shutdown_timeout_seconds = 15.0` s (`15.007 s` observed).
  - `phase23p_single_episode_collector.py:615`: correctly set `shutdown_mode = "SHUTDOWN_INCOMPLETE"`.
  - `phase23ac8_qualification_spec.py:1013`: `shutdown_honestly_classified` **rejected** `"SHUTDOWN_INCOMPLETE"` as `"unrecognized shutdown_mode='SHUTDOWN_INCOMPLETE'"`.
- **Impact on data:** None. All `200` control steps, `1,000` physics substeps, `40` obs frames, `scene_integrity_post`, `payload_sha256`, and `qualification_evaluation` completed **before** shutdown began.
- **Minimal proposed fix (NOT applied):** Recognize `"SHUTDOWN_INCOMPLETE"` as a valid honest shutdown classification in `phase23ac8_qualification_spec.py:1013` while keeping `shutdown_ok=False` for strict graceful-shutdown dataset qualification.

## 4. Payload & Zero-Force Assessment
- `HAS_TELEMETRY_FRAMES_IN_STDOUT: False` (expected with `PERSISTENCE_ENABLED=0` and `20,000`-byte stdout cap). Therefore `payload_sha256` (`0ee5474286ebd54ea42d45d49b434c20a1d95377c09149335756b6c2f0f05c3f`) could **not** be independently recomputed locally.
- **Zero-force separation:**
  - Telemetry field captured: **YES** (`1,000 / 1,000` substep samples evaluated).
  - Physically consistent with trajectory: **YES** (`peg_tip_z = 0.050765 m`, `15.765 mm` above `0.035 m` rim).
  - Actual contact detected: **NO**.
  - Force sensor response under load validated: **NOT YET**.

## 5. Physical Trajectory Reconstruction
- **Initial (`step=0`):** `hand = [0.339427, -0.0, 0.362796]`, `peg_tip = [0.339427, -0.0, 0.199396]`, `radial_err = 0.153657 m`, `dq = [0]*7`.
- **Final (`step=200`):** `hand = [0.480238, -0.009203, 0.214141]`, `peg_tip = [0.482952, -0.009791, 0.050765]`, `radial_err = 0.009841 m` (`min = 0.000865 m`), `attachment pos_err = 9.10e-8 m`, `rot_err = 0.000691 rad`, `hole_center_discrepancy = 0.0 m`.
- **FK validation:** Live per-step `telemetry_frames` were not returned, so full per-step FK-vs-sim residual verification remains pending the next diagnostic with diagnostic artifact retrieval enabled.

## 6. Next Controlled Contact Diagnostic Design (NOT Executed)
- Before running the next diagnostic:
  1. Owner approves the minimal `"SHUTDOWN_INCOMPLETE"` classification fix in `phase23ac8_qualification_spec.py`.
  2. Owner approves saving **one** diagnostic-only JSON (outside `/vol/sim_outputs/datasets/`, e.g. `/vol/sim_outputs/diagnostics/`) so full `telemetry_frames` and 500 Hz `force_matrix_w` arrays can be inspected and SHA-256 verified locally.
  3. Owner sets contact-diagnostic step count and stop conditions (all numerical force/torque/penetration safety thresholds remain `REQUIRES_OWNER_APPROVAL`; none invented here).
- **Controls preserved:** `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0` (previous single-run authorization is expired).

## 7. Final Conclusion
**`DIAGNOSTIC EVIDENCE VERIFIED — SHUTDOWN ISSUE UNDERSTOOD`**
