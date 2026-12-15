# HOROS PROBE-1 — Canonical Data Adapter Specification

**Implementation:** `Research-003/src/probe1_3d/probe1_data_adapter.py`  
**HDF5 Storage Source:** `Research-003/src/probe1_3d/data_storage.py`

---

## 1. Resolution of 34D vs. 37D State Representation
- **Canonical Physical State (`CANONICAL_STATE_DIM = 37`):**
  1. `joint_positions_rad`: indices `0..6` (`7D`, rad)
  2. `joint_velocities_rad_s`: indices `7..13` (`7D`, rad/s)
  3. `ee_pos_m`: indices `14..16` (`3D`, m, env world frame)
  4. `ee_quat_wxyz`: indices `17..20` (`4D`, unitless, normalized to unit norm with `w >= 0` hemisphere)
  5. `ee_vel_m_s`: indices `21..23` (`3D`, m/s)
  6. `obj_pos_m`: indices `24..26` (`3D`, m, env world frame)
  7. `obj_quat_wxyz`: indices `27..30` (`4D`, unitless, normalized to unit norm with `w >= 0` hemisphere)
  8. `obj_lin_vel_m_s`: indices `31..33` (`3D`, m/s)
  9. `obj_ang_vel_rad_s`: indices `34..36` (`3D`, rad/s)
- The earlier `34D` draft omitted `obj_ang_vel_rad_s` (`3D`). `probe1_data_adapter.py` preserves all fields in the canonical `37D` state vector without silently dropping `obj_ang_vel_rad_s`.

## 2. Action, Context & Timestamp Alignment
- **Action (`7D`):** `control_subactions[:, 0, :]` or `actions` (`ee_delta_pose` / `joint_pos_target_rad`).
- **Context (`8D`):** `PhysicalContextSpec` (`object_mass_kg`, `static_friction`, `dynamic_friction`, `peg_radius_m`, `peg_length_m`, `hole_radius_m`, `initial_alignment_offset_m[0..1]`).
- **Causal Windowing:** `obs_history = states[t - k + 1 : t + 1]`, `actions = actions[t : t + H]`, `target_states = states[t + 1 : t + 1 + H]`, enforcing `obs_timestamps_s[-1] <= action_timestamps_s[0]`.
