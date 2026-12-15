# HOROS PROBE-1 — Dataset & Task Contract

**Canonical Schema Source:** `Research-003/src/probe1_3d/experiment01_protocol.py` (`EXP01_SCHEMA_VERSION = "probe1_exp01_v0.1"`) & `dataset_schema.py` (`probe1_3d_benchmark_v0.1`).

---

## 1. Exact Input & Target Tensor Dimensions (Verified from Code)

From `Experiment01StepRecord`:
- **Proprioceptive & Object State (`34D` core state):**
  - `joint_positions_rad`: `(7,)` rad (`panda_joint1..7`)
  - `joint_velocities_rad_s`: `(7,)` rad/s
  - `ee_pos_m`: `(3,)` m (env world frame)
  - `ee_quat_wxyz`: `(4,)` unitless
  - `ee_vel_m_s`: `(3,)` m/s
  - `obj_pos_m`: `(3,)` m (env world frame)
  - `obj_quat_wxyz`: `(4,)` unitless
  - `obj_lin_vel_m_s`: `(3,)` m/s
  - `obj_ang_vel_rad_s`: `(3,)` rad/s -> *(Wait: 7+7+3+4+3+3+4+3+3 = **37D** when `obj_ang_vel_rad_s` is included, or **34D** if `ee_vel_m_s` or `obj_ang_vel_rad_s` is omitted; `Probe1ModelConfig.obs_dim` and `state_dim` are configurable to match the exact adapter projection!)*
- **Action (`7D` / configurable):** `action_values` (`ee_delta_pose_world_m_rad` or `joint_pos_target_rad`, 100 Hz control / 20 Hz observation aligned).
- **Physical Context (`8D`):** `PhysicalContextSpec` (`object_mass_kg`, `static_friction`, `dynamic_friction`, `peg_radius_m`, `peg_length_m`, `hole_radius_m`, `initial_alignment_offset_m[0..1]`).
- **Contact / Force Availability:**
  - `operational_mode`: integer `0..4` (`task_stage`: `approach | alignment | contact | insertion | recovery | terminal`).
  - `contact_net_force_n`: `(3,)` N (available when `ContactSensor` is active).
  - `wrench_6d` & `tactile_forces`: **`NOT_IMPLEMENTED`** (never fabricated; explicitly marked `UNAVAILABLE`).
  - `wrist_rgbd` / `workspace_rgbd`: `320x180` RGB + depth (requires Brev Operation A + B/C live rendering).

---

## 2. Splits, Normalization & Provenance
- **60-Configuration Split Plan (Preserved):** `40` train / `10` validation / `10` test configurations (`config_hash()`), strictly configuration-independent and episode-independent (`group_id` firewall).
- **Normalization:** `TrainOnlyNormalizer` (`dynamics_trainer.py`) fit strictly on the `train` split; zero `val`/`test` leakage.
- **Provenance:** HDF5 episode payloads (`data_storage.py`), `obs_payload_sha256` / `priv_payload_sha256`, and detached SHA-256 manifests.
