# HOROS PROBE-1 — Phase 0.4.9 Data Integrity Specification

**Implementation:** `Research-003/src/probe1_3d/probe1_data_adapter.py` & `Research-003/scripts/validate_probe1_dataset.py`

---

## 1. Hardened Integrity Contracts
1. **Action Contract (`ActionContractSpec`):**
   - Explicitly separates `ee_delta_pose_world_m_rad` (`env_world_frame`, 7D) from `joint_pos_target_rad` (`robot_joint_space`, 7D) at `100 Hz` control / `20 Hz` observation (`5:1` ratio).
   - `validate_action_contract()` rejects unsupported, non-finite, wrong-rate, or mixed action representations across episodes.
2. **Timestamp & Causal Integrity:**
   - `validate_episode_timestamps()` enforces finite, strictly monotonic (`dt > 0`), uniformly sampled (`|dt - 1/obs_hz| <= 1e-4 s`) timestamps.
   - `build_causal_training_windows()` enforces `obs_timestamps_s[-1] <= action_timestamps_s[0]`.
3. **Missing-Data Semantics (No Silent Zeroing):**
   - `require_object_velocities=True` (default) rejects missing `object_lin_vel_m_s` / `object_ang_vel_rad_s`.
   - When `require_object_velocities=False`, `state_feature_mask` marks unavailable channels `0.0` so `fit_masked_train_normalizer()` and `compute_loss()` exclude them completely.
   - `require_context=True` rejects missing `PhysicalContextSpec`; otherwise `context_available=False` and `context_provenance="UNAVAILABLE"` are recorded explicitly.
4. **Split & Leakage Audit (`audit_dataset_splits`):**
   - Detects overlapping `config_id`s, overlapping `episode_id`s, and duplicate trajectory content (`trajectory_sha256`), and supports strict `40/10/10` (`require_full_60_configs=True`) validation.
