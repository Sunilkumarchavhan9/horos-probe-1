# HOROS PROBE-1 — Action Execution Semantics

**Sources Audited:** `isaac_peginhole_env.py`, `trajectory_collector.py`, `probe1_data_adapter.py`

---

## 1. Control vs. Observation Cadence
- **Control frequency:** `100 Hz` (`10 ms` substep)
- **Observation frequency:** `20 Hz` (`50 ms` observation interval, `5:1` ratio)
- **Action representation ID:** `ee_delta_pose_world_m_rad_per_10ms` (or `joint_pos_target_rad`)

## 2. Subaction Selection (`control_subactions`)
- In `bundle_to_hdf5_payload()`, `action_values` has shape `(T, 7)` and `control_subactions` has shape `(T, 1, 7)` (first=last=mean=sum).
- In `isaac_peginhole_env.py`, `control_subactions` has shape `(T, 5, 6)` representing 5 consecutive 10ms `ee_delta_pose` substeps per 50ms observation step.
- `load_hdf5_episode_for_probe1(..., subaction_mode=...)` explicitly supports `"first"`, `"last"`, `"mean"`, and `"sum"` (default `"first"`), rejecting invalid modes rather than guessing silently.
