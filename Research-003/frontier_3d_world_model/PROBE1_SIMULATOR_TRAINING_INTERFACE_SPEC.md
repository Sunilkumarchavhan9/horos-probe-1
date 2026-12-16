# HOROS PROBE-1 — Simulator-to-Training Interface Specification

**Pipeline Path:** `Isaac Sim -> Experiment01StepRecord -> bundle_to_hdf5_payload() -> save_episode_hdf5() -> load_hdf5_episode_for_probe1() -> build_causal_training_windows() -> train_probe1_world_model() -> Probe1PyTorchWorldModel`

---

## 1. Audited & Resolved Schema Alignment
During Phase 0.4.10, auditing `trajectory_collector.py::bundle_to_hdf5_payload()` revealed a key-naming and action-dimension mismatch between the HDF5 producer and the Phase 0.4.8/0.4.9 loader:
- **Producer (`bundle_to_hdf5_payload()`):** Writes `joint_positions_rad`, `joint_velocities_rad_s`, `action_values`, `control_subactions` under `observables/`, and `obj_pos_m`, `obj_quat_wxyz`, `obj_lin_vel_m_s`, `obj_ang_vel_rad_s`, `operational_mode` under `privileged_targets/`.
- **Fix in `probe1_data_adapter.py`:** `load_hdf5_episode_for_probe1()` now resolves both `bundle_to_hdf5_payload()` keys and legacy `isaac_peginhole_env` keys (`joint_pos_rad`, `object_pos_m`, `actions`) seamlessly, and supports both `6D` (`control_subactions (T, 5, 6)`) and `7D` (`action_values (T, 7)`) action tensors.
