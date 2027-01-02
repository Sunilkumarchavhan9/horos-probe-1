# HOROS PROBE-1 — AC.32 Controlled Contact-Touch Diagnostic Specification

**Date:** 2027-01-01  
**Experiment ID:** `phase23ac32-v21-contact-touch-01`  
**Episode ID:** `p16_contact_touch_ac32_00`  
**Status:** `READY_FOR_OWNER_REVIEW` *(NOT `READY_TO_EXECUTE`)*  
**Controller:** `Research-003/src/probe1_3d/franka_contact_touch_diagnostic_ac32.py` (`probe1_contact_touch_diagnostic_ac32_v1.0`)  
**Controller SHA-256:** `eb701d6967893e13de73d986fd62a6c3f7b92427f754c4026e34e2593745221e`  
**Proposed Frozen Config:** `Research-003/configs/phase23ac32_contact_touch_01.json`  
**Config Canonical SHA-256:** `b3b7afdea2b276c2bf09bc57671360d08b5fdfbec997258da6b2fe673ab894c3`

## 1. Purpose
Execute a single, bounded, diagnostic-only contact touch near the `HoleFixture` rim (`z = 0.035 m`) to verify that `ContactSensor.data.force_matrix_w` produces valid, non-zero, physically consistent `500 Hz` force telemetry across all four wall filters (`wall_pos_x`, `wall_neg_x`, `wall_pos_y`, `wall_neg_y`) under actual physical contact.

## 2. Deterministic Stage Machine
`APPROACH` → `ALIGNMENT` → `CONTROLLED_DESCENT` → `CONTACT_DETECTION` → `CONTACT_HOLD` → `SAFE_RETRACTION` → `COMPLETE`  
*(Any safety or telemetry fault transitions immediately to fail-closed `ABORT` with `rejected = True` and `commanded_cartesian_delta_m = (0, 0, 0)`.)*

| Stage | Entry Condition | Action | Exit / Next Stage |
|---|---|---|---|
| `APPROACH` | Episode start | XY approach, Z hold at `hole_z + 0.040 m` (`0.075 m`) | `radial_err <= 0.004 m` → `ALIGNMENT` |
| `ALIGNMENT` | Coarse aligned | XY refine, Z hold at `hole_z + 0.008 m` (`0.043 m`) | `radial_err <= align_gate_m` and `lat_speed <= 0.02 m/s` → `CONTROLLED_DESCENT` |
| `CONTROLLED_DESCENT` | Aligned & settled | Vertical step `dz = -descent_step_m` (`-0.001 m`/step) | Force `>= threshold` → `CONTACT_DETECTION`; `tip_z <= hole_z - max_below_rim_m + 1e-6` or timeout → `SAFE_RETRACTION` |
| `CONTACT_DETECTION` | Valid contact force `>= threshold` | Stop vertical motion (`dx_ee = 0`) | Next step → `CONTACT_HOLD` |
| `CONTACT_HOLD` | Contact detected | Hold zero delta for `contact_hold_steps` (`5` steps = `50 ms` = `25` substeps @ `500 Hz`) | Hold complete → `SAFE_RETRACTION` |
| `SAFE_RETRACTION` | Hold complete or no-contact termination | Vertical retract `dz = +retract_step_m` (`+0.001 m`/step) to `hole_z + 0.008 m` (`0.043 m`) | Reached retract clearance → `COMPLETE` |
| `COMPLETE` | Retracted | Hold zero delta | `diagnostic_accepted = (contact_detected and contact_confirmed)` |
| `ABORT` | Safety/telemetry fault | Hold zero delta, `rejected = True` | Terminal (`diagnostic_accepted = False`) |

## 3. Fail-Closed Safety & Telemetry Guards
1. **Force-threshold abort:** checks **both** control-step force norm and peak `500 Hz` substep force norm against `abort_force_threshold_n`.
2. **Invalid force telemetry:** aborts on `contact_sensor_valid=False`, `None`, wrong shape, or non-finite values.
3. **Missing substep telemetry:** when `substep_force_norms_n` is provided, aborts if length `!= expected_substeps_per_control` (`5`) or any entry is non-numeric, negative, or non-finite.
4. **Timestamp & `dt_s` integrity:** aborts on non-positive/non-finite `dt_s`, invalid/negative/boolean `timestamp_ns`, or non-monotonic `timestamp_ns`.
5. **Max descent envelope & contact timeout:** safely retracts to `retract_clearance_m` with `contact_detected=False` and `diagnostic_accepted=False` if no contact occurs before reaching `hole_z - max_below_rim_m` or `max_descent_steps`.
6. **Hardware limits:** preserves Franka joint position, velocity, and acceleration clipping, lag-bounded `q_ref`, and nullspace joint-limit soft-margin repulsion (`0.15 rad`).

## 4. Parameter Provenance & Approval Table
| Parameter | Default Value | Provenance / Approval Status |
|---|---|---|
| `peg_radius_m` | `0.010` m | `GEOMETRY_VERIFIED_FROM_V2_1` |
| `hole_radius_m` | `0.01045` m | `GEOMETRY_VERIFIED_FROM_V2_1` |
| `approach_hover_clearance_m` | `0.040` m | `INHERITED_FROM_V2_1` |
| `fine_hover_clearance_m` | `0.008` m | `INHERITED_FROM_V2_1` |
| `coarse_alignment_threshold_m` | `0.004` m | `INHERITED_FROM_V2_1` |
| `max_lateral_speed_m_s` | `0.02` m/s | `INHERITED_FROM_V2_1` |
| `xy_step_limit_m` / `z_step_limit_m` | `0.0022` / `0.0010` m | `INHERITED_FROM_V2_1` |
| `expected_substeps_per_control` | `5` (`500 Hz / 100 Hz`) | `CONFIG_VERIFIED_500HZ_OVER_100HZ` |
| `contact_force_threshold_n` | `0.5` N | **`REQUIRES_ENGINEERING_APPROVAL`** |
| `abort_force_threshold_n` | `25.0` N | **`REQUIRES_ENGINEERING_APPROVAL`** |
| `descent_step_m` | `0.0010` m | **`REQUIRES_ENGINEERING_APPROVAL`** |
| `max_below_rim_m` | `0.0` m | **`REQUIRES_ENGINEERING_APPROVAL`** |
| `max_descent_steps` | `40` steps | **`REQUIRES_ENGINEERING_APPROVAL`** |
| `contact_hold_steps` | `5` steps | **`REQUIRES_ENGINEERING_APPROVAL`** |
| `retract_clearance_m` | `0.008` m | **`REQUIRES_ENGINEERING_APPROVAL`** |
| `descent_requires_fine_alignment` | `false` | **`REQUIRES_ENGINEERING_APPROVAL`** |

## 5. Mandatory Execution Boundaries
- `TRAINING_PERMITTED = 0`
- `PERSISTENCE_ENABLED = 0`
- `EXECUTION_AUTHORIZED = 0`
- `retries = 0`, `gpu = 1 x L40S`, `execution_timeout_s = 900`, `startup_timeout_s = 300`, `client_side_spend_guard_usd = 1.00`.
- Live launch requires a **separate, explicit owner authorization** bound to the final frozen config SHA-256.
