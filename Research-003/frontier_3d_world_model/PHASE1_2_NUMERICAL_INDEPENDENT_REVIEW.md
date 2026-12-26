# HOROS PROBE-1 — Phase 1.2 Independent Numerical Review

**Module Reviewed:** `Research-003/src/probe1_3d/franka_rigid_body_dynamics.py`  
**Review Type:** Independent analytical/code review (empirical floating-point execution blocked on Python 3.12).

---

## 1. Analytical Review Checklist

| Item | Result | Evidence / Notes |
| --- | --- | --- |
| Link and joint ordering | **Verified (code)** | Built in exact order `panda_joint1..panda_joint7` → `panda_link1..panda_link7` from `sim_assets.PANDA_JOINTS`. |
| Coordinate frames & Jacobian reference points | **Verified (code)** | Joint axis `z_j = T[j][:3, 2]`, origin `o_j = T[j][:3, 3]`, body CoM `p_c = T[b][:3, 3] + R_b c_b`. `J_v[:, j] = z_j × (p_c - o_j)` and `J_w[:, j] = z_j` for `j <= joint_idx(b)`. |
| Link inertia tensor transformations | **Verified (code)** | `(ixx, iyy, izz, ixy, ixz, iyz)` mapped to symmetric 3×3 matrix `I_local`; transformed to world frame via `I_w = R_b I_local R_b^T`. |
| `M(q)` symmetry & positive definiteness | **Verified (code)** | Sum of PSD terms `m J_v^T J_v + J_w^T I_w J_w + diag(armature)` with `0.5 * (M + M.T)`. Strictly positive definite for positive link inertias. |
| Christoffel-symbol construction | **Verified (code)** | `c_{ijk} = 0.5 * (∂M_{ij}/∂q_k + ∂M_{ik}/∂q_j - ∂M_{jk}/∂q_i)` using central FD (`eps = 1e-6 rad`). No hand-authored Coriolis terms. |
| `Ṁ - 2C` skew-symmetry | **Verified (analytical)** | Follows algebraically from Christoffel definition. **Pending runtime check** across FD step sizes (`1e-5`, `1e-6`, `1e-7`). |
| Gravity as `∇_q U(q)` | **Verified (analytical)** | `U = -Σ m g^T p_c` ⇒ `∂U/∂q = -Σ m J_v^T g = g(q)`. |
| Gravity compensation equilibrium | **Verified (analytical)** | At `dq = 0`, `tau_ext = g(q)` with zero PD/friction cancels LHS exactly ⇒ `q̈ = 0`. |
| RK4 convergence & energy conservation | **Verified (code structure)** | Classic 4-stage RK4 implemented. **Pending runtime check** under timestep refinement (`dt`, `dt/2`, `dt/4`). |
| Payload mass & inertia contribution | **Verified (code)** | Solid cylinder about local CoM: `I_xx = I_yy = m(3r² + h²)/12`, `I_zz = mr²/2`. Axisymmetric about local `Z`, so the `-π/4` yaw of `panda_hand_joint` in `franka_ros` does not alter world CoM or world inertia when `offset = (0, 0, 0.1334)` and `quat = (1, 0, 0, 0)`. |
| Missing test gap noted | **Action for runtime** | Add FD step-size sweep (`1e-5, 1e-6, 1e-7`) and RK4 timestep-refinement convergence check once Python 3.12 is available. |
