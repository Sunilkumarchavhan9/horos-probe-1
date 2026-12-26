# HOROS PROBE-1 — Phase 1 Read-Only Live Actuator Telemetry Schema

**Module:** `Research-003/src/probe1_3d/live_actuator_telemetry.py`  
**Schema Version:** `probe1_actuator_telemetry_v1.1` (validator also accepts `v1.0` sidecars)  
**Storage Mode:** Standalone sidecar JSON — existing HDF5 episode schema is preserved unchanged.  
**Operational Mode:** Strictly read-only (`read_only: true`). Never mutates simulator config, actuator targets, controller outputs, safety limits, or physics settings.

---

## 1. Top-Level Sidecar Structure

```json
{
  "schema_version": "probe1_actuator_telemetry_v1.1",
  "episode_id": "ep_pilot_0000",
  "read_only": true,
  "num_frames": 400,
  "config_snapshot": { ... },
  "frames": [ ... ]
}
```

Serialization is deterministic via `serialize_telemetry_json(payload)` (`sort_keys=True, indent=2, allow_nan=False`), with SHA-256 digest computed via `compute_telemetry_sha256(payload)`.

---

## 2. Configuration Snapshot (`config_snapshot`)

Extracted by `extract_actuator_config_snapshot(franka, physics_dt_s=..., decimation=...)`:

| Field | Type | Meaning | Unavailable Representation |
| --- | --- | --- | --- |
| `schema_version` | `str` | Schema identifier | Required |
| `read_only` | `bool` | Always `true` | Required |
| `joint_names` | `list[str] \| null` | Ordered joint names from `franka.joint_names` | `null` (`UNAVAILABLE`) |
| `units` | `dict[str, str]` | Explicit SI unit mapping for every telemetry field | Required |
| `actuators` | `dict[str, obj] \| null` | Per-group snapshot (`actuator_type`, `drive_mode`, `stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`) | `null` (`UNAVAILABLE`) |
| `articulation_and_solver` | `obj` | `solver_position_iteration_count`, `solver_velocity_iteration_count`, `enabled_self_collisions`, `disable_gravity`, `physics_dt_s`, `decimation` | `null` per missing key |
| `availability` | `dict[str, str]` | `"AVAILABLE"` / `"UNAVAILABLE"` for `actuators`, `joint_names`, `solver_iterations`, `physics_timing` | Required |

---

## 3. Per-Step 100 Hz Telemetry Frame (`frames[k]`)

Extracted by `capture_articulation_step_telemetry(...)`:

| Field | Shape | Unit | Availability Key |
| --- | --- | --- | --- |
| `step_idx` | scalar `int` | — | Must strictly increase |
| `timestamp_s` | scalar `float` | `s` | Finite, strictly increasing |
| `raw_joint_positions_rad` | `(7,) \| null` | `rad` | `availability.raw_joint_positions_rad` |
| `raw_joint_velocities_rad_s` | `(7,) \| null` | `rad/s` | `availability.raw_joint_velocities_rad_s` |
| `joint_accelerations_rad_s2` | `(7,) \| null` | `rad/s^2` | `availability.joint_accelerations_rad_s2` |
| `applied_joint_efforts_nm` | `(7,) \| null` | `N*m` | `availability.applied_joint_efforts_nm` |
| `computed_joint_efforts_nm` | `(7,) \| null` | `N*m` | `availability.computed_joint_efforts_nm` |
| `joint_targets_rad` | `(7,) \| null` | `rad` | `availability.joint_targets_rad` |
| `velocity_targets_rad_s` | `(7,) \| null` | `rad/s` | `availability.velocity_targets_rad_s` |
| `measured_actuator_commands_rad` | `(7,) \| null` | `rad` | `availability.measured_actuator_commands_rad` |
| `peg_tip_pos_m` | `(3,) \| null` | `m` | `availability.peg_tip_pos_m` |
| `cartesian_vel_m_s` | `(3,) \| null` | `m/s` | `availability.cartesian_vel_m_s` |
| `contact_force_n` | `(3,) \| null` | `N` | `availability.contact_force_n` |
| `collision_state` | `bool \| null` | — | `availability.collision_state` |
| `finite_check` | `obj` | — | `all_present_values_finite`, `non_finite_count`, `non_finite_fields` |

---

## 4. Data Integrity & Validation Rules (`validate_telemetry_sidecar`)

1. Missing simulator attributes are recorded strictly as JSON `null` (`None`), never fabricated as `0.0`.
2. Non-finite entries (`NaN`, `+Inf`, `-Inf`) inside vector signals are converted to `null` and recorded in `finite_check.non_finite_fields` and `finite_check.non_finite_count`.
3. `validate_telemetry_sidecar` rejects:
   - Unsupported `schema_version` or `read_only != true`
   - `num_frames != len(frames)`
   - Non-increasing `step_idx` or `timestamp_s`
   - Any field marked `"UNAVAILABLE"` that contains non-null data
   - Any non-finite number anywhere in a vector signal
