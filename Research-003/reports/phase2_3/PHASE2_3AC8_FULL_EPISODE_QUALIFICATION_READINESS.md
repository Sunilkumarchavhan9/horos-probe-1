# HOROS PROBE-1 — Phase 2.3AC.8 Full-Episode Qualification Readiness

**Date:** 2026-12-29 | **Mode:** OFFLINE ONLY (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`)
**Branch:** `research/probe1-p23-live-isaac-qualification` | **Base HEAD:** `ff50bf584e3a2641a56f979997268d1483fd77a3`

## 1. Repository & Evidence Audit
- **Working tree:** Clean except preserved untracked `.venv-torch/` and `Research-003/experiments/`.
- **Preserved SHA-256 hashes verified:**
  - `franka_peginhole_controller.py` (`v1`): `cb2fb67f3764cb7df5b3fbdcb6fb39980ed6a7bd5ccc3af797b2537a58189308`
  - `franka_peginhole_controller_v2.py` (`v2.0`): `03b22e32fbdbe0ee2a1f1344664bfadb51d33267c685dba58184835f97ef11ec`
  - `franka_peginhole_controller_v2_1.py` (`v2.1`): `e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75`
  - `pilot_plan_manifest.json` (LF normalized): `423f9c84f45771f89816e59ef48fc395a2a91e16eba6db07197113d8393d4791`
  - `phase23ac_arm_b_manifest.json`: `254766cdcff8668d02f0a45b3f34f7a7385fd7021702db6b5d768efd75907ca1`
- **Live diagnostic preserved verbatim:** [`phase23ac7_v21_diag_01_live_report.json`](phase23ac7_v21_diag_01_live_report.json) (`8,226` bytes, SHA-256 `a70c2d6a8060ef38cd286c496b674f7a6912f749c12ed4f5776933038a348b9e`).
- **Arm A evidence:** `p16_nominal_approach_00` and `p16_nominal_approach_01` untouched.

## 2. V2.1 Live Diagnostic Analysis (`phase23ac6-v21-diag-01` / `fc-01MB1CVXXR4H12JHP3J1TQHJSB`)
- **Outcome:** `DIAGNOSTIC_COMPLETED_WITH_FORCED_EXIT` (`200/200` steps, `1,000` substeps, `40` obs frames, `62s`, `NVIDIA L40S`, Driver `620.70.10`, `persisted=false`, `training_occurred=false`).
- **Joint safety:** Minimum margin **`0.25696 rad` (`14.7°`)** on `panda_joint4` at step `12` (offline DH FK rollout predicts `0.2618 rad`, matching live within `4.8 mrad`).
- **Cartesian progress:** Radial error `0.153657 m → min 0.000865 m → final 0.009841 m` (max `0.153754 m`, zero backward divergence).
- **Altitude:** `0.199354 m → 0.050765 m` (`15.8 mm` above hole mouth `z = 0.035 m`; offline DH FK predicts `0.05219 m`, within `1.42 mm`).
- **Scene integrity:** `6/6` passed pre & post (`pos_err = 91.0 nm`, `rot_err = 0.000691 rad`, `hole_discrepancy = 0.0 m`).

## 3. Trajectory Plots (Clearly Labeled)
All plots are **offline analytical DH FK rollouts** of `probe1_controller_v2_1` (NOT live PhysX arrays), overlaid with exact live `phase23ac6-v21-diag-01` anchor points:
- [`phase23ac8_v21_offline_joints.svg`](phase23ac8_v21_offline_joints.svg)
- [`phase23ac8_v21_offline_joint_margins.svg`](phase23ac8_v21_offline_joint_margins.svg)
- [`phase23ac8_v21_offline_peg_tip_xyz.svg`](phase23ac8_v21_offline_peg_tip_xyz.svg)
- [`phase23ac8_v21_offline_radial_error.svg`](phase23ac8_v21_offline_radial_error.svg)
- [`phase23ac8_v21_offline_joint_velocities.svg`](phase23ac8_v21_offline_joint_velocities.svg)

## 4. Missing Telemetry Report
Because `diagnostic_mode=True` forbade persistence, the inline summary JSON does **not** contain `telemetry_frames`. Specifically unavailable from the live run (not fabricated or reconstructed):
- Per-step `q_rad`, `dq_rad_s`, `q_target_rad`, nullspace correction magnitudes.
- Per-step `applied_torque_nm` and `computed_torque_nm`.
- Per-step `contact_force_n`, `ALTITUDE_SAFETY_LIFT` event counts, and recovery-cycle counts.

## 5. Forced-Shutdown Root-Cause Report
- **Observed:** `shutdown_ok=false`, `shutdown_timed_out=true`, `stop_duration_seconds=null`, `close_duration_seconds=null`, `shutdown_duration_seconds=15.008s`.
- **Root cause:** Native Omniverse Kit teardown inside `sim_app.close()` hangs under Modal gVisor (`Kernel 4.19.0-gvisor`). Simulation execution finished cleanly (`COMPLETE_APPROACH`, `failure_error=null`) **before** `shutdown()` entered.
- **Handling:** Existing bounded `15.0s` daemon thread timeout + honest `FORCED_EXIT` classification (`DIAGNOSTIC_COMPLETED_WITH_FORCED_EXIT`) is preserved. No silent reclassification to clean shutdown.

## 6. Full-Episode Qualification Specification & Pass/Fail Criteria
Implemented in [`phase23ac8_qualification_spec.py`](../../src/probe1_world_model/phase23ac8_qualification_spec.py):
- **New episode identity:** `p16_nominal_approach_v2_01` (distinct from `ep00`, `ep01`, `p16_nominal_approach_v2_00`).
- **Horizon:** `400` control steps (`100 Hz`), `2,000` physics substeps (`500 Hz`), `80` observation frames (`20 Hz`).
- **Hard gates (geometry/hardware-derived):** Official Franka joint/velocity/torque limits, zero collision/attachment failure, `6/6` pre/post scene integrity, `max_radial_divergence_m=0.10`, `joint_limit_soft_margin_rad=0.15`, `hole_clearance_m=0.00045`, exact controller provenance, `training_occurred=false`, honest shutdown classification.
- **Pending owner approval (not invented):** `min_required_insertion_depth_m`, `max_allowed_contact_force_n`, `max_allowed_altitude_error_m`.

## 7. Abort & Per-Step Diagnostic Telemetry Architecture
- `build_diagnostic_telemetry_record()` captures timestamps, physics substep counters, 7-DoF `q`/`dq`/`q_target`, lower/upper/min joint margins, torques, contact forces, peg tip, hole-relative position, radial error, insertion depth, task stage, safety events, `is_abort_frame`, and immutable controller provenance.
- `resolve_diagnostic_artifact_path()` enforces isolation under `diagnostics/phase23ac9_v21_telemetry/` and raises `ValueError` if any path traverses `datasets/`.

## 8. Proposed Phase 2.3AC.9 Execution Protocol (NOT EXECUTED)
- **Job ID:** `phase23ac9-v21-full-ep-01` (fresh unique ID; zero retries)
- **Episode ID:** `p16_nominal_approach_v2_01`
- **Controller:** `probe1_controller_v2_1` (`a656af07...`, SHA-256 `e8a9d5ebfa5b3c9137d2372be042a2903198f2e67e3a18c066bb75b82399de75`)
- **Physical params:** `peg_mass=0.35 kg`, `static_friction=0.45`, `dynamic_friction=0.38`, `hole_offset=[-0.0074, -0.01173]`, `seed=3402027`
- **Limits:** `400` steps / `2,000` substeps / `80` obs / `600s` max wall time / `NVIDIA L40S`
- **Cost estimate:** Warm `~$0.05–$0.07` (deadline max `$0.3901`; possible cold build `~$0.25`; client-side spend guard is not a provider hard cap)
- **Persistence:** Separate diagnostic destination only until owner approves the 3 pending thresholds for dataset qualification.

## 9. Remaining Risks & Next Milestone
- **Risks:** Full 400-step peg-hole contact dynamics, final insertion depth, and contact-force spikes under `v2.1` are not yet verified live.
- **Recommended next milestone:** Research owner approves the 3 pending numeric thresholds (`min_required_insertion_depth_m`, `max_allowed_contact_force_n`, `max_allowed_altitude_error_m`) and authorizes a single Phase 2.3AC.9 full 400-step live run.
