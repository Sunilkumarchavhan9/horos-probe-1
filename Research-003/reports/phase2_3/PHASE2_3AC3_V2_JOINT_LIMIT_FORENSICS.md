# HOROS PROBE-1 — Phase 2.3AC.3 Joint-Limit Forensics (`phase23ac-arm-b-01`)

**Date:** 2026-12-29
**Branch:** `research/probe1-p23-live-isaac-qualification`
**Target execution:** `phase23ac-arm-b-01` (`fc-01MB0QV6WB9N9YWYPA0VJKENY4`)
**Outcome:** `ABORTED_JOINT_LIMIT_VIOLATION` at step `171` (`persisted: false`)

## 1. Available Evidence & Missing Telemetry
- The inline abort report (`fc-01MB0QV6WB9N9YWYPA0VJKENY4`) does **not** include `telemetry_frames` or the aborting `q_rad` vector because `persisted: false` and the collector previously emitted no frame snapshot on abort.
- **Therefore, the exact offending joint index, measured position, and bound side at step 171 are NOT recoverable from existing logs** and are explicitly **NOT fabricated**.

## 2. Deterministic Offline Approximation (FK/IK & Lagged PD Plant)
Starting from `FRANKA_HOME_Q_RAD` toward `hole_center_xyz = (0.4926, -0.01173, 0.035)` (note: offline approximations only, not exact PhysX reproductions):

| Controller Config | Ideal FK/IK Result (400 steps) | Min Lower Margin | Min Upper Margin |
|---|---|---|---|
| `v1 (gain=1.5)` | hits `J2 UPPER` at step `370` (no floor) | `0.26219 rad` (J4) | `0.00000 rad` (J2) |
| `v2.0 (gain=0.0)` | **completes 400 steps** | `0.26187 rad` (J4) | `0.88785 rad` (J6) |
| `v2.0 (gain=0.5)` | **completes 400 steps** | `0.26187 rad` (J4) | `0.99933 rad` (J6) |
| `v2.0 (gain=1.5)` | **completes 400 steps** | `0.26187 rad` (J4) | `1.01626 rad` (J6) |
| `v2.0 (gain=3.0)` | **completes 400 steps** | `0.26187 rad` (J4) | `1.02355 rad` (J6) |

Lagged second-order PD-plant rollouts (`kp=120/60/40`, `kd=14/8/5`) likewise completed 400 steps inside joint limits for `gain = 0.0, 0.5, 1.5` (`min_low >= 0.3315 rad`, `min_up >= 1.2176 rad`).

## 3. Root-Cause Conclusion & Decision on `v2.1`
- **Is `nullspace_posture_gain = 0.0` confirmed as the cause?** **NO.** Offline FK/IK and lagged-PD approximations do not reproduce a joint-limit violation at step 171 for `v2.0 (gain=0.0)`.
- **Decision:** In accordance with strict scientific integrity, **no speculative `probe1_controller_v2.1` was manufactured.**
- **Actionable engineering fix implemented:** Added `abort_frame_snapshot` to `phase23p_single_episode_collector.py` so any future safety abort records the exact offending joint(s), side (`LOWER`/`UPPER`), measured `q_rad`, `limit_rad`, `margin_rad`, `dq_rad_s`, `q_target_rad`, `applied_torque_nm`, `contact_force_n`, `peg_tip_position_m`, `hole_relative_position_m`, and `task_stage` inline **without** persisting an incomplete dataset.

## 4. Proposed Next Step (Awaiting Owner Approval)
- Run **one** bounded live diagnostic using the exact same `v2.0` controller (with `abort_frame_snapshot` now active) — estimated warm L40S cost **`~$0.04`**, max `600s` — to capture the exact live offending joint at step 171 before designing `v2.1`.
