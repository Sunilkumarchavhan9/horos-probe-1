# HOROS PROBE-1 — Robot & Mesh Asset Validation Report

**Robot Asset:** Franka Emika Panda (7-DoF)  
**Upstream Repository:** `https://github.com/frankaemika/franka_ros`  
**Pinned Commit:** `ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`  
**License:** `Apache-2.0`  
**Implementation:** `Research-003/src/probe1_3d/sim_assets.py`

---

## 1. Asset Provenance & Physical Parameters

- **Kinematics & Joint Limits:** Exact origins, RPY rotations, Z-axes, position limits (`[-2.8973, 2.8973]` etc.), velocity limits (`2.175 / 2.610 rad/s`), and effort limits (`87 / 12 N·m`) extracted verbatim from `franka_description/robots/common/franka_arm.xacro` and `franka_description/robots/panda/joint_limits.yaml`.
- **Inertial Parameters:** Exact link masses (`panda_link0..panda_link7`) and 3x3 inertia tensors extracted verbatim from `franka_description/robots/common/inertial.yaml` (Gaz et al. identified parameters). No dimensions or inertials were invented.
- **Tool Attachment:** Fixed flange `panda_joint8` (`z = 0.107 m`) -> `peg_mount_joint` (`z = 0.030 m`) -> `peg_link` (`0.350 kg`, `r = 0.010 m`, `L = 0.060 m`).

## 2. Structural, FK & Mesh Validation Results

- **URDF Structural Check (`validate_urdf_structure`):** **PASS** (7 revolute joints, valid limits, positive inertials, `panda_link8` + `peg_link` present).
- **Forward Kinematics (`compute_panda_fk`):** **PASS** (exact SE(3) chain consistency verified at `q = 0`: `||peg_tip - panda_link8|| = 0.060 m`).
- **Peg & Hole Mesh Watertightness (`validate_obj_mesh_watertight`):** **PASS** (zero unmatched directed edges, positive enclosed volume, Euler characteristic $\chi = 2$ for peg cylinder and $\chi = 0$ for hole sleeve).
- **Note on Mesh Files:** Visual `.dae` / collision `.stl` paths reference `package://franka_description/meshes/...`; local physics simulation requires Isaac Lab's bundled Panda USD or `franka_description` mesh checkout on the Linux sim host.
