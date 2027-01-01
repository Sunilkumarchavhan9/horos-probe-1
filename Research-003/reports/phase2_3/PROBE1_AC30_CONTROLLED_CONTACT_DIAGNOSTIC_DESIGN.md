# HOROS PROBE-1 — AC.30 Controlled Contact Diagnostic Design & Safety Envelope

**Date:** 2027-01-01  
**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch / HEAD:** `research/probe1-p23-live-isaac-qualification` / `f82eaa30ef743403d0d0f1b3af247e3bc4ec4fc0` *(AC.29 local uncommitted, preserved)*  
**Mode:** **DESIGN ONLY** (zero source/config/threshold edits, zero commits, zero Modal/GPU/Isaac Sim launches, `TRAINING_PERMITTED=0`, `EXECUTION_AUTHORIZED=0`, `PERSISTENCE_ENABLED=0`)

## 1. Executive Summary
This document defines a minimal, bounded, scientifically defensible **controlled contact diagnostic** to verify whether `ContactSensor.data.force_matrix_w` produces valid, physically consistent `500 Hz` force telemetry under actual peg-to-HoleFixture contact (which AC.27 did not reach because it stopped `15.765 mm` above the `0.035 m` rim).

## 2. Verified Geometry & Reference Measurements (from AC.28)
- **Peg-tip altitude (`z`):** `0.199396 m` (initial) → `0.050765 m` (step `200`).
- **Hole-mouth rim altitude (`z`):** `0.035 m` (`vertical clearance = 0.015765 m` at step `200`).
- **Nominal peg / hole radii:** `peg_radius_m = 0.010 m`, `hole_radius_m = 0.01045 m` (radial clearance = `0.00045 m`, `450 µm`).
- **Mount integrity:** `pos_err = 9.10e-8 m`, `rot_err = 0.000691 rad`, `hole_center_discrepancy = 0.0 m`.
- **Caveat:** Reaching `z ≈ 0.035 m` in world coordinates does **not** by itself prove physical contact; contact must be corroborated by nonzero filtered `force_matrix_w` + consistent pose/velocity response.

## 3. Sensor & Telemetry Semantics (Verified in Source)
- Source: `extract_filtered_peg_wall_contact_force()` (`Research-003/src/probe1_3d/isaac_live_scene.py:683-755`).
- Input tensor: `ContactSensor.data.force_matrix_w`, shape `(N_env, N_body, 4, 3)`, world frame, units `N`.
- Filter order: `["wall_pos_x", "wall_neg_x", "wall_pos_y", "wall_neg_y"]`.
- Net wall force: vector sum `wall_forces.sum(axis=0)` (excludes `panda_hand`/`FixedJoint` coupling in `net_forces_w`; **never** falls back to `net_forces_w`).
- AC.12 substep capture: sampled after every physics substep (`500 Hz`, `5` per `100 Hz` control step), preserving `per_filter_vectors_n` and `per_filter_norms_n` separately so opposing-wall forces cannot cancel silently.

## 4. Bounded Contact Approach Protocol
1. **Pre-run checks:** `SCENE_INTEGRITY_VERIFIED == true`, initial `(q, dq)` recorded, `hole_center_discrepancy == 0.0 m`.
2. **Approach budget:** At V2.1's `z_step_limit_m = 0.0010 m` (`1.0 mm`/step) and `15.765 mm` remaining clearance from step `200`, ~`16`–`30` additional control steps suffice to reach `z ≈ 0.035 m` under pure vertical motion (plus settling margin). **A bounded `260`–`300` control-step cap** (`1,300`–`1,500` physics substeps, `500 Hz`) is strictly smaller and more defensible than arbitrarily running `400` steps — exact cap requires owner approval.
3. **Incremental descent:** Use existing unmodified `probe1_controller_v2_1` (`z_step_limit_m = 0.0010 m`, `approach_hover_clearance_m = 0.040 m`, `fine_hover_clearance_m = 0.008 m`, `min_safe_approach_clearance_m = 0.004 m`).
4. **Immediate abort & retention:** Abort on joint-limit violation, invalid/NaN telemetry, missing `force_matrix_w`, or owner-approved force/penetration threshold breach; retain **one** diagnostic-only JSON via AC.29 (`retain_diagnostic_artifact()`, outside `/datasets/`, `PERSISTENCE_ENABLED=0`, `TRAINING_PERMITTED=0`).
5. **Shutdown handling:** Accept honest `SHUTDOWN_INCOMPLETE` classification (AC.29 fix) without discarding telemetry; never report incomplete shutdown as `GRACEFUL`.

## 5. Safety Envelope & Threshold Approval Status
| Quantity | Existing Source Value / Origin | Qualification Status |
|---|---|---|
| Normal / sustained force | `25.0 N` (`excessive_force_threshold_n`, controller) | `REQUIRES_OWNER_APPROVAL` (`None`) |
| Peak contact force | `50.0 N` (heuristic `2×` proposal) | `REQUIRES_OWNER_APPROVAL` (`None`) |
| Sustained-force min duration | `0.02 s` (proposal) | `REQUIRES_OWNER_APPROVAL` (`None`) |
| Force-magnitude integral (`N*s`) | No numeric proposal | `REQUIRES_OWNER_APPROVAL` (`None`) |
| Contact detection threshold | `0.5 N` (`contact_force_threshold_n`, controller) | Controller only — `REQUIRES_OWNER_APPROVAL` for qualification |
| Joint position / velocity limits | Official `FRANKA_PANDA_CFG` hardware limits | Enforced in collector |
| Lateral force / peg penetration / torque limits | No approved qualification limit | `REQUIRES_OWNER_APPROVAL` |
| Altitude tracking error | `0.050 m` (`altitude_error_abort_m`, controller) | `REQUIRES_OWNER_APPROVAL` (`None`) |
| Insertion depth / stable frames | `0.0175 m` / `5` frames (proposals) | `REQUIRES_OWNER_APPROVAL` (`None`) |

*(All 7 existing qualification thresholds remain `None / REQUIRES_OWNER_APPROVAL`.)*

## 6. Historical `496.85 N` Anomaly (`ep01`, `step=212`, `sim=1065`)
- Recorded at `stage=recovery`, `tip_z = 0.03542 m` (`0.42 mm` above `0.035 m` rim), pure `+Z` vector `[0.009, 0.035, 496.85]`, with `torque_saturation=False` and `velocity_limit_violation=False`.
- **What IS proven:** coincided temporally and spatially with the peg tip crossing the hole-mouth rim (`z ≈ 0.035 m`) in the `100 Hz` sampled stream.
- **What is NOT proven:** whether it was a single-substep PhysX rigid-body impact spike, summed multi-wall contact force, or a sampling artifact — **requires** AC.12's `500 Hz` per-substep and per-filter `force_matrix_w` telemetry + AC.29 diagnostic artifact retention.

## 7. Distinct Telemetry Acceptance Outcomes
1. **`CONTACT_DETECTED`**: At least one valid `force_matrix_w` sample exceeds the approved contact-detection floor with corroborated pose/rim proximity.
2. **`FORCE_TELEMETRY_VALID`**: All substeps valid/finite, monotonic timestamps, exact `5` substeps/control step, consistent world frame (`N`), non-canceling `per_filter_vectors_n` + `per_filter_norms_n`, physically plausible force direction (`+Z` upward normal on rim contact), and verified SHA-256 round-trip via AC.29.
3. **`CONTACT_DIAGNOSTIC_ACCEPTED`**: Both above hold **and** owner reviews/accepts the observed rim-contact behavior (including shutdown classification and FK-vs-sim agreement).

## 8. Exact Owner Approvals Required for AC.31
1. Approve committing AC.29 (optional, recommended before live run).
2. Approve bounded step cap (e.g. `260`–`300` control steps) & `900 s` timeout / `$1.00` client-side estimate guard.
3. Approve **diagnostic-only artifact return** (`allow_diagnostic_artifact_return=True`, non-dataset path) so full `telemetry_frames` can be verified locally.
4. Approve any contact-abort safety ceiling (or run under existing controller bounds only).
5. Grant explicit single-run execution authorization (`owner_authorized=True`, `execution_authorized=1`) using pinned image `im-wL9XuJayzChwRHFFcTmd43` and verified EULA record.

*(No live execution authorized here. Stop after AC.30.)*
