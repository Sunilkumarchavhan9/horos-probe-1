# HOROS PROBE-1 — Franka Emika Panda Asset Integration Audit

**Source:** `Research-003/src/probe1_3d/sim_assets.py`  
**Upstream:** `https://github.com/frankaemika/franka_ros` @ `ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98` (`Apache-2.0`)

---

## 1. Verified vs. Blocked Asset Properties

| Property | Status | Details |
| :--- | :---: | :--- |
| Joint names & ordering (`panda_joint1..7`, `panda_joint8`) | **VERIFIED (Code)** | Exact order from `franka_arm.xacro` |
| Joint limits (`lower`, `upper`, `velocity`, `effort`) | **VERIFIED (Code)** | Exact values from `joint_limits.yaml` |
| Link transforms & fixed flange (`z = 0.107 m`) | **VERIFIED (FK)** | `compute_panda_fk` verified (`||peg_tip - panda_link8|| = 0.060 m`) |
| Inertial parameters (`panda_link0..7`) | **VERIFIED (Code)** | Exact Gaz et al. values from `inertial.yaml` |
| Robot base frame & tool frame (`peg_link`, `peg_tip`) | **VERIFIED (Code)** | SI metric units (`m`, `rad`, `kg`, `N·m`) |
| **`package://franka_description/meshes/...` URI resolution** | **BLOCKED locally** | Visual `.dae` and collision `.stl` meshes are **not** vendored in `Research-003/`. Structural URDF validation does **not** establish Isaac Sim USD import. |

## 2. Isaac Lab v2.3 Import Path

On the Linux Isaac Lab host, use either:
1. Isaac Lab's built-in `isaaclab_assets.robots.franka.FRANKA_PANDA_CFG` USD + rigid `peg_link` attachment at `panda_link8`, OR
2. Checkout `frankaemika/franka_ros` @ `ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98` and convert via Isaac Sim `UrdfConverterCfg` so `package://franka_description/...` resolves to local `.dae`/`.stl` meshes.
