# HOROS PROBE-1 — P63.3 Canonical Data Contract

## 1. Non-Negotiable Invariants

1. **Zero Privileged Leakage:** Model inference inputs MUST NEVER contain `mu_true`, `mass_kg`, `clearance`, `contact_modes` (ground-truth), `rewards`, `seeds`, or `privileged` metadata.
2. **Strict Schema Separation:** Legacy `15D/6D` & `23D/5D` (`hctt.py`), variable-contact `23D/12D/21D` (`hctt_n.py`), and humanoid `29-DoF/26D/RGB` (`groot_teleop_g1.py`) are separate embodiment schemas—never cross-pad or truncate.
3. **Explicit Units & Coordinate Frames:**
   - Linear positions/deformations: `mm` in `ContactToken` (`OBJECT_ORIGIN`, `COM_RELATIVE`, `WORLD`, or `UNKNOWN`; never default `UNKNOWN` to `OBJECT_ORIGIN` for `[0,0,0]`), `m` for SI lever arms / state kinematics.
   - Forces: `N`; Torques/Moments: `N*m`; Mass: `kg`; Inertia: `kg*m^2`; Compliance: `N/mm`; Time: `s` (100 Hz = `0.01 s`, 200 Hz = `0.005 s`, 1000 Hz = `0.001 s`).

---

## 2. Canonical HCTT-N Proprioceptive-Tactile Episode Schema (100 Hz)

| Field | Shape & Dtype | Visibility | Description |
|---|---|---|---|
| `sample_id` | scalar `str` | Model-visible | Opaque HMAC-derived episode identifier |
| `task` | scalar `str` | Model-visible | Task identifier |
| `timestamps_s` | `(T,)` `float64` | Model-visible | Monotonic 100 Hz timestamps (`dt = 0.01 s`) |
| `states` | `(T, 23)` `float32` | Model-visible | Proprioceptive state at step `t` |
| `actions` | `(T, 12)` `float32` | Model-visible | Canonical 12D action vector |
| `wrenches` | `(T, 6)` `float32` | Model-visible | 6-axis resultant wrench `[Fx, Fy, Fz, Mx, My, Mz]` |
| `contact_tokens` | `(T, 5, 21)` `float32` | Model-visible | `ContactToken` v1.1.0 21D vectors (`ContactStatus`, normal/shear, slip, geometry, `GeometryValidity`, `CoordinateFrame`) |
| `contact_mask` | `(T, 5)` `bool` | Model-visible | Active contact mask; sum per step must be `0` or in `{3, 4, 5}` |
| `next_states` | `(T, 23)` `float32` | Target-only | Next step state `s_{t+1}` (for `delta_state[k] = s_{t+k+1} - s_{t+k}`) |
| `next_wrenches` | `(T, 6)` `float32` | Target-only | Next step wrench `w_{t+1}` |

---

## 3. Canonical Multimodal Humanoid Extension Schema (Future Gate E1/E2)

When External Gates `E1`–`E2` are satisfied, multimodal humanoid episodes must additionally specify:
- **Temporal Synchronization:** Explicit `timestamps_s` per stream with causal zero-order-hold or causal resampling from 1000 Hz tactile -> 100 Hz proprioception -> 30 Hz RGB-D (never future-interpolating 30 Hz frames into 100 Hz windows).
- **Floating-Base & Whole-Body State:** `base_pose_world` `(T, 7)` `[x, y, z, qw, qx, qy, qz]` (`m`, `WORLD`), `base_twist` `(T, 6)` (`m/s`, `rad/s`), `joint_positions` `(T, 29)` (`rad`), `joint_velocities` `(T, 29)` (`rad/s`).
- **3D Scene & Object Targets:** `head_rgbd` / `wrist_rgbd` with camera intrinsics/extrinsics, plus separated target-only `object_poses_world` `(T, K, 7)` and per-contact ground-truth forces/modes/identifiability masks (`provenance_hash` SHA-256 verified).
