# HOROS PROBE-1 — Phase 2.3V Trajectory Analysis (`p16_nominal_approach_00`)

**Date:** 2026-12-28  
**Branch:** `research/probe1-p23-live-isaac-qualification`  
**Mode:** Strictly offline, read-only forensic analysis (`TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`)

## 1. Immutable Artifact Verification
| Check | Expected | Verified |
|---|---|---|
| Raw file path (local, untracked) | `Research-003/experiments/phase23u_verified_ep00/p16_nominal_approach_00.json` | `1,630,300` bytes |
| Raw file SHA-256 | `51effc2734ec93eb7877f8d612ad9f4c44bd47a4f2905e6119b2b343ad575e53` | **MATCH** |
| Canonical `payload_sha256` | `29d42f5f1967192addde37e423d92bbfba5206b232a4b4dd034998fed12b1776` | **MATCH** |
| Schema / Controller commit | `probe1_p23p_single_episode_v1.0` / `e6fe623991d75dbd87630bd0a3560fccd5a14315` | **MATCH** |

No re-run, overwrite, deletion, or recommit was performed on the episode dataset.

---

## 2. Executive Summary — Why Peg Insertion Failed

**The peg was not physically attached to the Franka hand in the live Isaac Sim scene.** It spawned as an unattached dynamic rigid body and immediately fell straight down under gravity (`a_z = -9.8100 m/s²` identically on all 9 consecutive intervals, steps `1..9`), bounced off the hole fixture edge at step `10`, and came to rest upright on the table (`z_tip = 0.060000 m`, `z_root = 0.030000 m`, bottom at `z = 0.000 m`). Because the peg position never responded to robot motion, the controller ran **open loop** for all 400 steps, swinging the Franka arm up to **0.523 m away** from the peg (`q1` excursion `0.580 rad`, `q3` excursion `0.517 rad`).

Two secondary defects were also proved directly from source code and telemetry:
1. **Hole center mismatch (`14.84 mm`):** `IsaacLabFrankaBackend.start()` spawns the physical USD `HoleFixture` at default `(0.500, 0.000)`, while `step_control()` passes `hole_mouth = (0.500 + dx, 0.000 + dy) = (0.49641, 0.01440)` to the controller.
2. **Peg-tip endpoint sign (`+0.030 m` vs `-0.030 m`):** `compute_peg_tip_pos_w()` adds `+0.5 * peg_length_m` along peg local `+Z`, reporting the **top face** of an upright cylinder (`0.060 m` when resting on `z = 0.0`) rather than the bottom insertion tip (`0.000 m`).

---

## 3. Trajectory Reconstruction (All 400 Frames)

| Metric | Value |
|---|---|
| Frames / duration / ordering | `400` frames, `0.010 s → 4.000 s`, strictly increasing timestamps |
| Task-stage counts | `approach`: `388`, `contact`: `11`, `terminal`: `1` |
| Initial `peg_tip_position_m` (step `0`) | `[0.500000, 0.000000, 0.148901]` (`v = [0.0, 0.0, -0.13734] m/s`) |
| Final `peg_tip_position_m` (step `399`) | `[0.499833, 0.000085, 0.060000]` |
| `peg_tip_z` range | `[0.060000, 0.148901]` m |
| Radial error vs controller target `(0.49641, 0.01440)` | min `14.575 mm`, max `21.291 mm`, final `14.719 mm` (vs `0.450 mm` clearance) |
| Radial error vs nominal hole `(0.50000, 0.00000)` | min `0.000 mm`, final `0.187 mm` |
| Axial distance from hole mouth (`z = 0.035 m`) | min `25.000 mm`, final `25.000 mm` |
| Free-fall acceleration `a_z` (steps `1..9`) | `[-9.81, -9.81, -9.81, -9.81, -9.81, -9.81, -9.81, -9.81, -9.81]` m/s² |
| First rebound / impact step | step `10` (`t = 0.11 s`, `a_z = +86.37 m/s²`, `v_x = +0.4577 m/s`) |
| Filtered wall contact frames | `15` non-zero, `11` ≥ `0.5 N`, peak `12.494 N` at step `13` (`F = [6.476, 0.0, 10.685] N`) |
| Franka FK tip vs recorded `peg_tip` diff | initial `0.16833 m` → final `0.52266 m` |
| Joint excursion `|q[399] - q[0]|` (rad) | `[0.5804, 0.3066, 0.5171, 0.2626, 0.2103, 0.1888, 0.0000]` |

### Stage & Mode Transitions
- `0 → 2` (`approach → contact`): steps `12, 15, 28, 33`
- `2 → 0` (`contact → approach`): steps `14, 22, 29, 34`
- `0 → 4` (`approach → terminal`): step `399` (`t = 4.00 s`)

---

## 4. Root-Cause Hypothesis Verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1. Coordinate transform / tip sign** | **PROVED (Secondary)** | `compute_peg_tip_pos_w()` (`isaac_live_scene.py:198-207`) adds `+0.5 * peg_length_m` (`+0.030 m`) along local `+Z`, reporting the top face (`0.060 m`) when upright on `z = 0.0` rather than the bottom insertion tip (`0.000 m`). That shifted reported contact altitude from `0.035 m` to `0.089–0.094 m`. |
| **H2. Peg geometry / unattached rigid body** | **PROVED (Primary)** | `attach_peg_to_hand_usd()` (`isaac_live_scene.py:286`) is called by legacy `trajectory_collector.py:859-881` but **never called** by `IsaacLabFrankaBackend._build_default_runtime_objects()` (`phase21_episode_collector.py:284-320`). Free-fall at `-9.8100 m/s²` across steps `1..9` and `0.523 m` FK-to-peg divergence prove physical decoupling. |
| **H3. Target hole center mismatch** | **PROVED (Secondary)** | Physical USD hole fixture spawns at `HoleFixtureSpec.center_xy = (0.50, 0.0)` while `step_control()` adds `hole_offset_xy_m = [-0.00359, 0.01440]` to `hole_xy`, placing the controller target `14.841 mm` away from the real hole. |
| **H4. Controller convergence failure** | **CONSEQUENCE OF H2** | Controller stayed in `XY_APPROACH` for `388/400` steps because `radial_err = 14.719 mm > 4.0 mm` remained frozen while the arm moved open-loop. Controller itself was not unstable or saturated. |
| **H5. Contact detection / transition** | **REJECTED** | Filtered wall sensor (`force_matrix_w`) accurately reported `15` non-zero frames and triggered `approach → contact` (`mode 0 → 2`) on every frame with `|F| >= 0.5 N`. |
| **H6. Termination conditions** | **REJECTED** | Episode ran to exact horizon `step 399`, transitioned cleanly to `terminal` (`mode 4`), and emitted `COMPLETE_APPROACH`. It did not claim `TASK_SUCCESS`. |
| **H7. Initial state / approach offset** | **PARTIAL (Contributing)** | `FRANKA_HOME_Q_RAD` places FK `panda_hand` at `[0.3394, 0.0000, 0.3628]` and FK `peg_tip` at `[0.3394, 0.0000, 0.1994]` — `160.6 mm` in `-X` from the nominal hole at `(0.50, 0.0)`. |

---

## 5. Smoke-25 Controller & Safety Telemetry Audit

The pinned controller (`e6fe623991d75dbd87630bd0a3560fccd5a14315`) was **not modified**.

| Safety / Telemetry Check | Measured Result | Status |
|---|---|---|
| Numerical finiteness (all signals, 400 frames) | `True` (0 NaN/Inf) | PASS |
| Torque saturation / limit violations | `0 / 400` | PASS |
| Velocity limit violations | `0 / 400` (max `21.27%` on J6: `0.5553 / 2.610 rad/s`) | PASS |
| Joint position limit margins | min lower `0.2324 rad`, min upper `1.3227 rad` | PASS |
| Peak applied torque | J2 `1.9473 Nm` (`2.24%` of `87 Nm`); J5 `0.1972 Nm` (`1.64%` of `12 Nm`) | PASS |
| `applied_torque == computed_torque` | max diff `0.000000000 Nm` | PASS |
| Collision violation flags | `0 / 400` (note: collector hard-codes `False`) | CAVEAT |
| `contact_force_n` availability | `AVAILABLE` (`400 / 400`, filtered `force_matrix_w`) | PASS |
| `wrench_6d` availability | `UNAVAILABLE` (`null`, `0 / 400` — not attached in scene) | HONEST |
| Action continuity `||Δq_target||` | min `0.00095`, mean `0.00293`, max `0.01270 rad` | PASS |

---

## 6. Generated Analysis Artifacts
- Timestamped metrics CSV: [`phase23v_ep00_trajectory_metrics.csv`](phase23v_ep00_trajectory_metrics.csv)
- Compact JSON summary: [`phase23v_ep00_analysis_summary.json`](phase23v_ep00_analysis_summary.json)
- Plots:
  - [`phase23v_peg_tip_trajectory.svg`](phase23v_peg_tip_trajectory.svg)
  - [`phase23v_errors_and_contact.svg`](phase23v_errors_and_contact.svg)
  - [`phase23v_stage_and_mode.svg`](phase23v_stage_and_mode.svg)

---

## 7. Smallest Controlled Next Experiment (Proposal Only — Do Not Launch)

Before running a second single diagnostic episode (`p16_nominal_approach_00_v2` or new approved ID), fix **only** the three scene/kinematics integration defects (leave the canonical manifest and Smoke-25 controller untouched):
1. **Wire `attach_peg_to_hand_usd()`** into `IsaacLabFrankaBackend._build_default_runtime_objects()` (and verify attachment via `verify_peg_hand_attachment()` right after `reset_episode()`, failing closed if `pos_err_m > 0.002 m` or `rot_err_rad > 0.02 rad`).
2. **Align hole center & initial peg offset** consistently with `episode_spec_to_scene_spec()`: keep `hole_mouth_xy = (0.50, 0.0)` matching the physical USD `HoleFixture`, and apply `hole_offset_xy_m` only to the peg/attachment offset (or spawn the physical fixture at the offset if intended — pick one single source of truth).
3. **Verify `peg_tip` endpoint sign** (`+0.5 * L` vs `-0.5 * L`) against the USD `panda_hand` local `+Z` orientation in a 1-step kinematic smoke test before running a full 400-step episode.
