# HOROS PROBE-1 — Field Provenance Matrix (Simulator to Training Tensor)

| Canonical Tensor Slice / Field | Simulator Source (`Experiment01StepRecord`) | HDF5 Group & Key (`bundle_to_hdf5_payload`) | Adapter Destination | Units & Frame | Availability Mask / Missing Behavior |
|---|---|---|---|---|---|
| `states_37d[:, 0:7]` | `joint_positions_rad` | `observables/joint_positions_rad` | `obs_history` / `target_states` | `rad`, Franka 7-DoF | Required (`1.0`) |
| `states_37d[:, 7:14]` | `joint_velocities_rad_s` | `observables/joint_velocities_rad_s` | `obs_history` / `target_states` | `rad/s`, Franka 7-DoF | Required (`1.0`) |
| `states_37d[:, 14:17]` | `ee_pos_m` | `observables/ee_pos_m` | `obs_history` / `target_states` | `m`, env world | Required (`1.0`) |
| `states_37d[:, 17:21]` | `ee_quat_wxyz` | `observables/ee_quat_wxyz` | `obs_history` / `target_states` | unitless `wxyz` (`w>=0`) | Normalized; zero-norm rejected |
| `states_37d[:, 21:24]` | `ee_vel_m_s` | `observables/ee_vel_m_s` | `obs_history` / `target_states` | `m/s`, env world | Required (`1.0`) |
| `states_37d[:, 24:27]` | `obj_pos_m` | `privileged_targets/obj_pos_m` | `obs_history` / `target_states` | `m`, env world | Required (`1.0`) |
| `states_37d[:, 27:31]` | `obj_quat_wxyz` | `privileged_targets/obj_quat_wxyz` | `obs_history` / `target_states` | unitless `wxyz` (`w>=0`) | Normalized; zero-norm rejected |
| `states_37d[:, 31:34]` | `obj_lin_vel_m_s` | `privileged_targets/obj_lin_vel_m_s` | `obs_history` / `target_states` | `m/s`, env world | `require_object_velocities=True` or masked `0.0` |
| `states_37d[:, 34:37]` | `obj_ang_vel_rad_s` | `privileged_targets/obj_ang_vel_rad_s` | `obs_history` / `target_states` | `rad/s`, env world | `require_object_velocities=True` or masked `0.0` |
| `actions` | `action_values` | `observables/action_values` or `control_subactions` | `WorldModelInput.actions` | contract-checked | Mixed/wrong-rate rejected |
| `context (8D)` | `PhysicalContextSpec` | `attrs["physical_context_json"]` or caller | `WorldModelInput.context` | SI (`kg`, `m`, unitless) | `require_context=True` or `UNAVAILABLE` |
| `task_stages` | `operational_mode` (`0..4`) | `privileged_targets/operational_mode` | `Probe1EpisodeData.task_stages` | int `0..4` | Separate from `contact_events` |
| `contact_events` / `failure_labels` | `NOT_AVAILABLE` unless wired | `privileged_targets/contact_events` | `target_modes` / `target_failures` | int / binary | Masked `0.0` when absent |
| `wrench_6d` / `tactile_forces` / `recovery` | `NOT_IMPLEMENTED` | Not written | Not loaded | N/A | Marked `NOT_IMPLEMENTED` |
