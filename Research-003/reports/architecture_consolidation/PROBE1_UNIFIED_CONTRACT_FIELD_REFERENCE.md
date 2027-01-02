# HOROS PROBE-1 — Unified Contract Field Reference (`probe1_unified_embodied_v1.0`)

**Coordinate Frame:** `world` | **Units:** Strict SI (`m`, `m/s`, `rad`, `rad/s`, `N`, `N*m`, integer `ns`)

| Field | Shape / Type | Unit | Validity Mask | Missing-Data Rule |
|---|---|---|---|---|
| `control_step_idx` | `int >= 0` | step | required | Rejects invalid/negative |
| `timestamp_ns` | `int64` | `ns` | required | Rejects bool/non-int |
| `control_dt_s` | `float` | `s` | required | Must be finite and `> 0` |
| `joint_pos_rad` | `(7,) float32` | `rad` | `masks.joint_pos` | Required, finite |
| `joint_vel_rad_s` | `(7,) float32` | `rad/s` | `masks.joint_vel` | Required, finite |
| `action_q_target_rad` | `(7,) float32` | `rad` | `masks.action` | Required, finite |
| `ee_pos_w_m` | `(3,) float32 \| None` | `m` | `masks.ee_pose` | `None` if absent |
| `ee_quat_wxyz` | `(4,) float32 \| None` | unit quat | `masks.ee_pose` | `None` if absent |
| `contact_normal_force_w` | `(3,) float32 \| None` | `N` | `masks.contact_normal_force_w` | `None` / `NaN` when missing (never `0`) |
| `contact_friction_force_w` | `(3,) float32 \| None` | `N` | `masks.contact_friction_force_w` | `None` / `NaN` when missing (never `0`) |
| `contact_resultant_force_w` | `(3,) float32 \| None` | `N` | `masks.contact_resultant_force_w` | `normal + friction` **only** when both valid |
| `per_wall_*_force_w` | `(4, 3) \| None` | `N` | same as net | Preserves `wall_pos_x/neg_x/pos_y/neg_y` |
| `wrench_6d` | `None` | `N, N*m` | `masks.wrench_6d = False` | Always unavailable in `v1.0` |

## Privileged Keys Strictly Rejected From Observable Inputs
`mu_static`, `mu_kinetic`, `static_friction`, `dynamic_friction`, `friction_mu`, `restitution`, `contact_offset_m`, `rest_offset_m`, `stick_radius`, `bristle_state`, `bristle_deflection`, `bristle_velocity`, `mass_kg`, `peg_mass_kg`, `hole_offset_xy_m`, `peg_pose_se3`, `hole_pose_se3`.
