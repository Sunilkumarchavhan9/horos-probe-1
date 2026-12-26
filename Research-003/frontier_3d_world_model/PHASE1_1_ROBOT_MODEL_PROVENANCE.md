# HOROS PROBE-1 — Phase 1.1 Robot Model Provenance

**Source Module:** `Research-003/src/probe1_3d/sim_assets.py`  
**Upstream Repository:** `https://github.com/frankaemika/franka_ros`  
**Pinned Commit:** `ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`  
**License:** `Apache-2.0`  
**Inertial Source:** Gaz et al. (`franka_description/robots/common/inertial.yaml`)  
**Joint Limits:** `franka_description/robots/panda/joint_limits.yaml`  
**Kinematics:** `franka_description/robots/common/franka_arm.xacro`

---

## 1. Seven Arm Joints (`PANDA_JOINTS`)

| Joint | Parent → Child | Origin `xyz` (m) | Origin `rpy` (rad) | Limits `[lo, hi]` (rad) | Vel Limit (rad/s) | Effort Limit (N·m) |
| --- | --- | --- | --- | --- | ---: | ---: |
| `panda_joint1` | `link0 → link1` | `(0.0, 0.0, 0.333)` | `(0, 0, 0)` | `[-2.8973, 2.8973]` | `2.1750` | `87.0` |
| `panda_joint2` | `link1 → link2` | `(0.0, 0.0, 0.0)` | `(-π/2, 0, 0)` | `[-1.7628, 1.7628]` | `2.1750` | `87.0` |
| `panda_joint3` | `link2 → link3` | `(0.0, -0.316, 0.0)` | `(π/2, 0, 0)` | `[-2.8973, 2.8973]` | `2.1750` | `87.0` |
| `panda_joint4` | `link3 → link4` | `(0.0825, 0.0, 0.0)` | `(π/2, 0, 0)` | `[-3.0718, -0.0698]` | `2.1750` | `87.0` |
| `panda_joint5` | `link4 → link5` | `(-0.0825, 0.384, 0.0)` | `(-π/2, 0, 0)` | `[-2.8973, 2.8973]` | `2.6100` | `12.0` |
| `panda_joint6` | `link5 → link6` | `(0.0, 0.0, 0.0)` | `(π/2, 0, 0)` | `[-0.0175, 3.7525]` | `2.6100` | `12.0` |
| `panda_joint7` | `link6 → link7` | `(0.088, 0.0, 0.0)` | `(π/2, 0, 0)` | `[-2.8973, 2.8973]` | `2.6100` | `12.0` |

---

## 2. Link Inertials (`PANDA_INERTIALS`, tuple order `(ixx, iyy, izz, ixy, ixz, iyz)`)

| Link | Mass (kg) | CoM `xyz` (m) | `(ixx, iyy, izz, ixy, ixz, iyz)` (kg·m²) |
| --- | ---: | --- | --- |
| `panda_link0` *(fixed)* | `0.629769` | `(-0.041018, -0.00014, 0.049974)` | `(0.00315, 0.00388, 0.004285, 8.2904e-7, 0.00015, 8.2299e-6)` |
| `panda_link1` | `4.970684` | `(0.003875, 0.002081, -0.04762)` | `(0.70337, 0.70661, 0.009117, -0.000139, 0.006772, 0.019169)` |
| `panda_link2` | `0.646926` | `(-0.003141, -0.02872, 0.003495)` | `(0.007962, 0.028110, 0.025995, -0.003925, 0.010254, 0.000704)` |
| `panda_link3` | `3.228604` | `(0.027518, 0.039252, -0.066502)` | `(0.037242, 0.036155, 0.010830, -0.004761, -0.011396, -0.012805)` |
| `panda_link4` | `3.587895` | `(-0.05317, 0.104419, 0.027454)` | `(0.025853, 0.019552, 0.028323, 0.007796, -0.001332, 0.008641)` |
| `panda_link5` | `1.225946` | `(-0.011953, 0.041065, -0.038437)` | `(0.035549, 0.029474, 0.008627, -0.002117, -0.004037, 0.000229)` |
| `panda_link6` | `1.666555` | `(0.060149, -0.014117, -0.010517)` | `(0.001964, 0.004354, 0.005433, 0.000109, -0.001158, 0.000341)` |
| `panda_link7` | `0.735522` | `(0.010517, -0.004252, 0.061597)` | `(0.012516, 0.010027, 0.004815, -0.000428, -0.001196, -0.000741)` |

---

## 3. Payload & Gravity Convention

- **Flange (`panda_link8`):** Fixed offset `(0.0, 0.0, 0.107) m` from `panda_link7`.
- **Peg payload (`isaac_live_scene.py`):** Solid cylinder `mass = 0.350 kg`, `radius = 0.010 m`, `length = 0.060 m`, mounted via `UsdPhysics.FixedJoint` at `(0.0, 0.0, 0.1334) m` relative to `panda_hand` (`0.107 + 0.1334 = 0.2404 m` from `panda_link7`).
- **World gravity:** `[0.0, 0.0, -9.81] m/s²`. Robot links have `disable_gravity = True`; peg payload has `disable_gravity = False` (default).

---

## 4. Missing / Unverified External Assets

- **Raw `.urdf` / `.usd` file SHA-256:** No standalone `.urdf` or `.usd` file is checked into the repository; kinematics/inertials are encoded as Python constants in `sim_assets.py` (which provides `build_franka_panda_peg_urdf()` + `urdf_sha256` computed dynamically at runtime).
- **Isaac Lab v2.3.2 `panda_hand` USD inertia:** Not present in `sim_assets.PANDA_INERTIALS`.
- **Isaac Lab v2.3.2 `FRANKA_PANDA_CFG` actuator settings:** Not vendored locally; requires owner-authorized live capture via `live_actuator_telemetry.py`.
