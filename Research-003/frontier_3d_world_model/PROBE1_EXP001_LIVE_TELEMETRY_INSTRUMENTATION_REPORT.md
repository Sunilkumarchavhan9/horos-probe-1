# HOROS PROBE-1 — Read-Only Live Actuator & Physics Telemetry Instrumentation

**Module:** `Research-003/src/probe1_3d/live_actuator_telemetry.py`  
**Schema Version:** `probe1_actuator_telemetry_v1.0`  
**Mode:** Strictly **read-only** sidecar JSON (existing HDF5 schema preserved unchanged).  
**Unit Tests:** `Research-003/tests/test_coupled_plant_and_telemetry.py` (**`4 passed in 3.62s`**).

---

## 1. Captured Read-Only Fields

### Configuration Snapshot (`extract_actuator_config_snapshot`)
- Per actuator group (`franka.actuators`): `actuator_type`, `drive_mode`, `stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`.
- Articulation & solver (`franka.cfg.spawn`): `solver_position_iteration_count`, `solver_velocity_iteration_count`, `enabled_self_collisions`, `disable_gravity`, `physics_dt_s`, `decimation`.
- Explicit `availability` map (`"AVAILABLE"` vs. `"UNAVAILABLE"`).

### Per-Step 100 Hz Frame (`capture_articulation_step_telemetry`)
- `step_idx`, `timestamp_s`
- `raw_joint_positions_rad` (7), `raw_joint_velocities_rad_s` (7), `joint_accelerations_rad_s2` (7)
- `applied_joint_efforts_nm` (7), `computed_joint_efforts_nm` (7)
- `joint_targets_rad` (7), `measured_actuator_commands_rad` (7)
- `peg_tip_pos_m` (3), `cartesian_vel_m_s` (3), `contact_force_n` (3), `collision_state`
- Explicit per-signal `availability` dictionary.

### Sidecar Persistence (`write_actuator_telemetry_sidecar`)
Writes a standalone JSON sidecar containing `schema_version`, `episode_id`, `read_only: true`, `num_frames`, `config_snapshot`, and `frames`.

---

## 2. Safety & Integrity Guarantees
- **Zero mutation:** Verified in unit tests that input tensors/arrays are untouched.
- **No fabricated zeros:** Missing/unavailable attributes (`None` or non-finite values) are emitted strictly as `null` (`None`) with `"UNAVAILABLE"` availability status.
- **Zero timing/behavior change:** Not wired into live simulation until explicitly authorized for the next diagnostic run; no controller gains, safety limits, or physics settings were modified.
