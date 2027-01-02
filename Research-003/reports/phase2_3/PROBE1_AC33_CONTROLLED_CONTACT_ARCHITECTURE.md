# HOROS PROBE-1 — AC.33 Controlled-Contact Architecture

**Date:** 2027-01-01  
**Diagnostic ID:** `probe1_ac33_ac32s_contact_touch_v1.0`  
**Controller:** `probe1_contact_touch_diagnostic_ac32s_v1.0` (`6171e49f0624e147e5a0ea1ab6f287a73861ec0d45554563a0b82867274029dc`)  
**Status:** **`READY_FOR_OWNER_REVIEW`**

## 1. End-to-End Stage Flow
`APPROACH` → `ALIGNMENT` → `CONTROLLED_DESCENT` → `CONTACT_DETECTION` → `CONTACT_HOLD` → `SAFE_RETRACTION` → `COMPLETE`  
*(Fail-closed `ABORT` reachable from every active state.)*

## 2. Verified Component Interface Contracts
| Component | Input | Output | Frame / Units / Rate |
|---|---|---|---|
| Robot state & FK | `q_rad (7,)`, `dq_rad_s (7,)` | `peg_tip_pos_m (3,)`, `peg_tip_vel_m_s (3,)`, `peg_axis_error_rad` | `world` / `m, m/s, rad` / `100 Hz` |
| Contact sensor | `ContactSensor.data.force_matrix_w (N_env, N_body, 4, 3)` | Summed 3D wall force + 4 per-filter vectors & norms (`wall_pos_x`, `wall_neg_x`, `wall_pos_y`, `wall_neg_y`) | `world` / `N` / `500 Hz` (`0.002 s`) |
| AC.32S controller | `q_curr`, `peg_tip_*`, `contact_force_n`, `substep_force_norms_n (5,)`, `control_dt_s`, `timestamp_ns` | `q_target (7,)`, `stage`, `commanded_descent_velocity_m_s`, `rejected`, `abort_reason` | `world` / `m/s, m, s` / `100 Hz` (`0.010 s`) |
| Artifact serializer | Raw `probe1_p23p_single_episode_v1.1` payload | `modal_rpc_zlib_b64_v1` bundle with `payload_sha256` + `compressed_sha256` | Ephemeral `/tmp` only (`PERSISTENCE_ENABLED=0`) |
| Shutdown guard | Subprocess teardown | `GRACEFUL` vs `SHUTDOWN_INCOMPLETE` (`shutdown_lifecycle_complete`) | Preserves telemetry honestly |
