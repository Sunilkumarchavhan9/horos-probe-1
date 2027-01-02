# HOROS PROBE-1 — AC.37P3 Pinned Sensor API Audit

**Date:** 2027-01-02  
**Pinned Stack:** Isaac Sim `5.1.0` | Isaac Lab `2.3.2` | Commit `37ddf626871758333d6ed89cf64ad702aef127d0`

## Verified Gaps in `isaac_live_scene.py`
| API / Field | Present in `isaac_live_scene.py`? | Finding |
|---|---|---|
| `ContactSensor.data.force_matrix_w` | **YES** (`lines 696–755`) | Normal contact force, world frame `N`, shape `(N_env, N_body, 4, 3)` |
| `ContactSensor.data.friction_forces_w` | **NO** | **Not read** (`0` matches in `isaac_live_scene.py`) |
| `ContactSensor.data.net_forces_w` | **YES** (`line 768`) | Aggregate normal force (intentionally excluded from task force) |
| `ContactSensorCfg.track_friction_forces` | **NO** | **Not enabled** (`0` matches in `isaac_live_scene.py`) |
| `ContactSensorCfg.filter_prim_paths_expr` | **YES** (`lines 473–480`, `557`) | 4 wall filters: `wall_pos_x`, `wall_neg_x`, `wall_pos_y`, `wall_neg_y` |
| `ContactSensorCfg.max_contact_data_count_per_prim` | **NO** | **Not explicitly set** (`0` matches in `isaac_live_scene.py`) |

## Offline Honesty Note
Isaac Lab v2.3.2 source resides inside remote image `im-wL9XuJayzChwRHFFcTmd43` and is **not** cloned locally; exact runtime behavior of `friction_forces_w` and `max_contact_data_count_per_prim` under Isaac Sim `5.1.0` must be confirmed in the separate owner-authorized sensor-only live run.
