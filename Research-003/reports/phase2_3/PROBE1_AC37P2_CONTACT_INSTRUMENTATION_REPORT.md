# HOROS PROBE-1 — AC.37P2 Contact Instrumentation Report

**Date:** 2027-01-02  
**Primary Source:** `Research-003/src/probe1_3d/isaac_live_scene.py` (`lines 553–558`, `690–815`)

## Verified Scene Instrumentation
| Channel | API / Source | Status | Frame / Units | Rate |
|---|---|---|---|---|
| Filtered wall contact force | `ContactSensor.data.force_matrix_w` (`(N_env, N_body, 4, 3)`) | **`AVAILABLE`** (live no-contact verified in AC.31) | World frame, `N` | `500 Hz` (`update_period=0.0`) |
| Unfiltered net force | `ContactSensor.data.net_forces_w` | Intentionally **excluded** from task force | World frame, `N` | `500 Hz` |
| 6-axis wrist F/T wrench | `wrench_6d` | **`NOT_IMPLEMENTED`** | — | — |
| Contact torque vector | Not emitted by `force_matrix_w` | **`UNAVAILABLE`** | — | — |
| Visuotactile taxel array | `tactile_sensor` | **`NOT_IMPLEMENTED`** | — | — |

## Technical Assessment
- Valid **simulator** `3D` linear contact-force measurement at `500 Hz` across `[wall_pos_x, wall_neg_x, wall_pos_y, wall_neg_y]` **is technically supported** via `extract_filtered_peg_wall_contact_force()`, with strict shape, finiteness, and filter-count validation and **zero** fallback to `net_forces_w`.
- **Not equivalent to a physical wrist load cell:** no contact torque, no hardware calibration, and **under-load** live response remains unverified (`AC.31` recorded `0 / 1,300` nonzero samples).
- **Zero-force & missing-data handling:** Missing/NaN/wrong-shape/wrong-filter-count buffers fail closed immediately (`status: "UNAVAILABLE"` or `"FAILED"`).
