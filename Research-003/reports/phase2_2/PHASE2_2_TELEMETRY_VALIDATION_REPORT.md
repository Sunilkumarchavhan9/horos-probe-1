# HOROS PROBE-1 — Phase 2.2 Telemetry Validation Report

- **Schema & Unit Honesty Status:** `TELEMETRY_READY` (software contract verified; live values pending container run)
- **Live Actuator Values Measured:** `false`

## Signal Contract Enforced by `IsaacLabFrankaBackend`
- Required per-step: `timestamp_ns`, `simulation_step`, `control_step_idx`, `q_rad[7]`, `dq_rad_s[7]`, `q_target_rad[7]`
- Optional (recorded as `null` + `UNAVAILABLE` when absent or non-finite — **never** fabricated as zeros):
  - `applied_torque_nm[7]`
  - `computed_torque_nm[7]`
  - `contact_force_n[3]` (strictly from filtered `force_matrix_w`, never unfiltered `net_forces_w`)
  - `wrench_6d[6]` (wrist F/T sensor not attached in current scene)
- Derived kinematics (computed only when peg root state is exposed):
  - `peg_tip_position_m[3]`, `peg_tip_velocity_m_s[3]`, `hole_relative_position_m[3]`

## Remaining Live Inspection Items
Once Modal `L40S` is approved and started, the short non-episode smoke test will record the actual resolved `FRANKA_PANDA_CFG` actuator gains/limits, PhysX solver iterations, and torque/contact buffer availability.
