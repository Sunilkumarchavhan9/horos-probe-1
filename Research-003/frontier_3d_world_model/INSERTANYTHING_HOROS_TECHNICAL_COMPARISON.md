# InsertAnything vs. HOROS PROBE-1 — Technical Comparison & Integration Inventory

**Reference Repository:** `https://github.com/mzhsoul/InsertAnything` (BSD 3-Clause License, Copyright (c) 2026, InsertAnything contributors)  
**Target:** HOROS PROBE-1 (`Research-003`, Isaac Sim 5.1.0 / Isaac Lab v2.3.2)

---

## 1. Component-by-Component Comparison

| Component | InsertAnything Reference | HOROS PROBE-1 (`Research-003`) | Key Differences & Reusable Logic | Compatibility Risks & Required Modifications |
|---|---|---|---|---|
| **Contact Sensor Config** | `ContactSensorCfg(prim_path=".../HeldAsset/.*", filter_prim_paths_expr=[".../FixedAsset/.*"])`, explicitly separating `peg_hole` vs `gripper_peg` | `ContactSensorCfg(prim_path=spec.peg.prim_path, filter_prim_paths_expr=[".../HoleFixture/wall_pos_x", ".../wall_neg_x", ".../wall_pos_y", ".../wall_neg_y"])` | Both use `ContactSensorCfg` with `filter_prim_paths_expr`; HOROS already targets the 4 `HoleFixture` walls. | Must preserve `env_0` / `{ENV_REGEX_NS}` prim path resolution; do not mix `gripper_peg` fingertip forces with `peg_hole` wall forces. |
| **Force Extraction** | `fingertip_contact.py`: `sensor.data.force_matrix_w[:, 0].sum(dim=1)` (filtered); `insertanything_env.py`: `net_forces_w.sum(dim=1)` only when `bilateral_contact` is off | `trajectory_collector.py` & `isaac_live_scene.py` read `net_forces_w[0, 0]` (unfiltered!), capturing `37–41 kN` peg-hand coupling force | **Reusable pattern:** Extract `force_matrix_w` summed over the `HoleFixture` filter dimension (`force_matrix_w[0, 0].sum(dim=0)`), handle NaNs/shape `(N_env, N_body, N_filter, 3)` fail-closed. | In Isaac Lab 2.3.2, `force_matrix_w` can be `None` if `filter_prim_paths_expr` is empty; must validate shape, finiteness, and filter count explicitly. |
| **Force Filtering & Smoothing** | Optional EMA (`alpha = 0.25`) + tare (`raw - tare`) in `insertanything_env.py` | Raw instantaneous vector norm `||F||` fed directly to `FrankaPegInHoleController` & `evaluate_episode_outcome()` | **Reusable pattern:** Bounded NaN-safe handling and optional EMA smoothing/tare for noisy PhysX impulses; keep raw `force_matrix_w` preserved in HDF5 for world-model ground truth. | Smoothing must not hide genuine contact onset or introduce future leakage. |
| **Franka & Control** | Operational-space torque control (`compute_dof_torque` with `jacobian`, `arm_mass_matrix`, `default_dof_pos_tensor` near hole) | 7-DoF DLS IK joint-position targets (`FrankaPegInHoleController`) starting from `FRANKA_HOME_Q_RAD` | HOROS uses joint-position targets (`action_dim=7`) matching the frozen GRU world model; **do not** replace with 6-DoF OSC torque control. | Keep `joint_pos_target_rad` contract intact. |
| **Peg & Hole Geometry** | Articulation-based `HeldAsset` & `FixedAsset` USD meshes | `CylinderCfg` (`Peg`) + 4 `CuboidCfg` walls (`HoleFixture`), `FixedJoint` mount | HOROS geometry & `FixedJoint` provenance already pass `verify_effective_simulator_config()` in `smoke-08` & `pilot-02`. | Keep existing `HoleFixtureSpec` and `PegRigidBodySpec` unchanged. |
| **Trajectory Collection & Eval** | RL rollout / `tactile_datalogger.py` | Isolated per-`scene_hash` subprocesses + causal 5:1 `100 Hz -> 20 Hz` HDF5 + SHA-256 manifests | HOROS collection & provenance pipeline is stricter and already validated; keep intact. | None. |

---

## 2. Reusable Component Inventory (BSD 3-Clause Attribution Preserved)

1. **`force_matrix_w` Filtered Contact Extraction (`fingertip_contact.py` pattern):**
   - Extract `sensor.data.force_matrix_w` (shape `(num_envs, num_bodies, num_filters, 3)`), verify finiteness/NaN handling, and sum over the filter dimension (`force_matrix_w[0, 0].sum(dim=0)`) so only `HoleFixture/wall_*` contacts are measured and `panda_hand` / `FixedJoint` coupling forces are excluded.
2. **Explicit Filter-Ordering & Wall-Contact Attribution:**
   - Map `filter_prim_paths_expr` (`wall_pos_x`, `wall_neg_x`, `wall_pos_y`, `wall_neg_y`) to per-wall force norms for diagnostic inspection while preserving the 3D net wall-contact vector `contact_net_force_n` for `Experiment01StepRecord` / HDF5.
3. **NaN / Non-Finite Guard:**
   - Fail closed (or mark unavailable, never fabricate `0.0`) if `force_matrix_w` is `None` or contains NaNs/Infs.

---

## 3. License Attribution
Patterns adapted from `InsertAnything` (`https://github.com/mzhsoul/InsertAnything`, Copyright (c) 2026, InsertAnything contributors) are used in compliance with the **BSD 3-Clause License**.
