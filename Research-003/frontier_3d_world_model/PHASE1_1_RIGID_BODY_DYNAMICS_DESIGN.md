# HOROS PROBE-1 — Phase 1.1 Rigid-Body Dynamics Design

**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-coupled-dynamics-telemetry`  
**Base HEAD:** `15729ea507909b6c75e516f905ba9ab2490be950`  
**Module:** `Research-003/src/probe1_3d/franka_rigid_body_dynamics.py`  
**Legacy Effective Model (preserved):** `Research-003/src/probe1_3d/coupled_franka_plant.py`  
**Accepted Smoke-25 Controller:** `e6fe623991d75dbd87630bd0a3560fccd5a14315` (unchanged)

---

## 1. Governing Equation

```text
M(q) q̈ + C(q, q̇) q̇ + g(q) + τ_friction(q̇) = τ_actuator(q, q̇, q_target) + τ_ext
```

### Forward Kinematics
Derived directly from `sim_assets.PANDA_JOINTS` (`franka_ros` commit `ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`):
- `T_0 = I_4`
- For `j = 0..6`: `T_{j+1} = T_j · SE3(xyz_j, rpy_j) · Rot_z(q_j)`
- Joint origin `o_j = T_{j+1}[:3, 3]`, joint axis `z_j = T_{j+1}[:3, 2]`

### Body Jacobians & Mass Matrix `M(q)`
For each moving body `b ∈ {panda_link1..panda_link7, peg_payload}` attached at `joint_idx`:
- `p_{c,b}(q) = p_b(q) + R_b(q) c_b`
- `I_{w,b}(q) = R_b(q) I_{local,b} R_b(q)^T`
- `J_{v,b}[:, j] = z_j × (p_{c,b} - o_j)`, `J_{ω,b}[:, j] = z_j` for `j ≤ joint_idx(b)`
- `M(q) = diag(armature) + Σ_b (m_b J_{v,b}^T J_{v,b} + J_{ω,b}^T I_{w,b} J_{ω,b})`

Symmetrized via `0.5 * (M + M^T)` and strictly positive definite by construction.

### Christoffel-Symbol Coriolis Matrix `C(q, q̇)`
No hand-authored cross-joint velocity terms are retained in `FrankaRigidBodyDynamics`.
- `∂M/∂q_k` is computed via central finite difference (`christoffel_fd_eps = 1e-6 rad`).
- `c_{ijk}(q) = 0.5 * (∂M_{ij}/∂q_k + ∂M_{ik}/∂q_j - ∂M_{jk}/∂q_i)`
- `C_{ij}(q, q̇) = Σ_k c_{ijk}(q) q̇_k`
- Guarantees skew-symmetry of `Ṁ(q, q̇) - 2 C(q, q̇)`.

### Potential Energy & Gravity `g(q)`
- World gravity: `g_world = [0, 0, -9.81] m/s²`.
- `robot_disable_gravity` and `peg_disable_gravity` are independently configurable (defaulting to `True` / `False` to match `isaac_live_scene.py`).
- `U(q) = -Σ_{b active} m_b g_world^T p_{c,b}(q)`
- `g(q) = ∇_q U(q) = -Σ_{b active} m_b J_{v,b}(q)^T g_world`

### Friction, Actuator Drive & Integration
- Friction: `τ_friction(q̇) = c_coulomb ⊙ tanh(q̇ / ε) + c_viscous ⊙ q̇`.
- Actuator: `τ_actuator = clip(k_p ⊙ (q_target - q) - k_d ⊙ q̇, -τ_lim, +τ_lim)` with per-joint boolean saturation mask.
- Integrator: Classic **RK4** (`step_rk4`) at `physics_dt_s = 0.002 s`, `decimation = 5` (`100 Hz` control period), with optional joint position/velocity clamping.

---

## 2. Unresolved External Parameters

1. **`panda_hand` inertial parameters:** Not present in `sim_assets.PANDA_INERTIALS` (only `panda_link0`..`panda_link7` and the `0.350 kg` peg cylinder are included).
2. **Live Isaac Lab v2.3.2 `FRANKA_PANDA_CFG`:** `stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`.
3. **PhysX articulation solver settings:** position/velocity solver iteration counts.
4. **Physical joint friction coefficients:** unmeasured until torque telemetry is captured.
