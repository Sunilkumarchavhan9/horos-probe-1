# HOROS PROBE-1 — Trajectory Data Schema Specification

**Schema Version:** `probe1_3d_trajectory_v0.2`
**Authoritative Code:** `Research-003/src/probe1_3d/trajectory_schema.py`
**Rates:** `100 Hz` control (`dt = 0.01` s, `5` substeps per obs) / `20 Hz` observation (`dt = 0.05` s), `500 Hz` physics (`physics_dt = 0.002` s).

---

## 1. Episode-Level Fields (`TrajectoryRecord`)

| Field | Type | Description |
|---|---|---|
| `trajectory_id` | `str` | Unique episode identifier (non-empty) |
| `environment_id` | `str` | Environment identifier (e.g., `probe1_franka_peginhole_v1`) |
| `simulation_version` | `str` | Pinned simulator version (e.g., `isaacsim_5.1.0_isaaclab_v2.3.2`) |
| `random_seed` | `int` | Non-negative deterministic RNG seed (`>= 0`) |
| `steps` | `tuple[TrajectoryStepRecord, ...]` | Strictly time-increasing 20 Hz observation steps |
| `success_label` | `bool` | Whether task insertion succeeded |
| `failure_label` | `Optional[str]` | `None` if `success_label=True`; non-empty failure tag otherwise |
| `termination_reason` | `str` | One of `success`, `timeout`, `penetration_limit`, `force_limit`, `workspace_bounds`, `joint_limit`, `simulator_error` |

---

## 2. Step-Level Fields (`TrajectoryStepRecord`)

| Field | Shape / Type | Units | Coordinate Frame | Notes |
|---|---|---|---|---|
| `timestamp` | `float` | `s` | Episode clock | Strictly increasing (`0.05` s steps) |
| `robot_state` | `RobotStateRecord` | — | — | Nested observable robot state |
| `joint_positions` | `(7,)` `float32` | `rad` | Joint space | `panda_joint1..7` |
| `joint_velocities` | `(7,)` `float32` | `rad/s` | Joint space | `panda_joint1..7` |
| `end_effector_pose` | `(4, 4)` `float32` | `m`, unitless `R` | Env world (`SE(3)`) | `panda_link8` flange pose |
| `action` | `(5, 6)` `float32` | `[m, m, m, rad, rad, rad]` | Env world | 5x `100 Hz` `ee_delta_pose_world_m_rad_per_10ms` |
| `peg_pose` | `(4, 4)` `float32` | `m`, unitless `R` | Env world (`SE(3)`) | **Privileged** (never fed to non-privileged baselines) |
| `hole_pose` | `(4, 4)` `float32` | `m`, unitless `R` | Env world (`SE(3)`) | **Privileged** |
| `contact_observations` | `ContactObservationRecord` | `N` / `N*m` | World / local | `peg_net_force_w` `(3,)` N, optional `peg_wall_force_matrix_w` `(4, 3)` N; `wrench_6d` & `tactile_sensor` currently `NOT_IMPLEMENTED` |
| `rgb_observation` | `dict[str, (180,320,3)]` | `[0..255]` `uint8` | Camera `ros` frame | Keys: `wrist_rgbd`, `workspace_rgbd` |
| `depth_observation` | `dict[str, (180,320)]` | `m` (`> 0`) | Camera `ros` frame | `distance_to_image_plane`, finite |
| `task_phase` | `str` | — | — | `approach`, `alignment`, `contact`, `insertion`, `recovery`, `terminal` |
| `recovery_action` | `bool` | — | — | `True` if step executes recovery policy |

---

## 3. Provenance & Governance

- Every collected dataset must record `isaacsim_version`, `isaaclab_commit` (`37ddf626871758333d6ed89cf64ad702aef127d0`), `franka_commit` (`ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`), `random_seed`, and SHA-256 payload digests via `EpisodeManifestRecord`.
- Privileged fields (`peg_pose`, `hole_pose`, ground-truth contact arrays) must remain strictly separated from observable model inputs (`assert_no_privileged_keys`).
