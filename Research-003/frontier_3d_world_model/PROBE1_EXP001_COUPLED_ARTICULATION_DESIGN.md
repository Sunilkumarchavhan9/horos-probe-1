# HOROS PROBE-1 — Coupled 7-DoF Articulation Design

**Module:** `Research-003/src/probe1_3d/coupled_franka_plant.py`  
**Branch:** `research/probe1-coupled-dynamics-telemetry`  
**Accepted Controller:** `e6fe623` (`FrankaPegInHoleController`, **unchanged**)  
**Frozen GRU SHA-256:** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (**unchanged**)

---

## 1. Mathematical Formulation

```text
M(q) q̈ + C(q, q̇) q̇ + g(q) + τ_friction = τ_actuator
```

- **Symmetric positive-definite mass matrix `M(q)` (guaranteed by construction):**
  ```text
  M(q) = diag(I_eff + armature) + Σ_k (r_k r_k^T) * (1 + 0.05 cos(q1 - q3))
  ```
  Rank-1 PSD outer-product terms couple **`(J0, J2)`**, **`(J0, J6)`**, and **`(J2, J6)`** while keeping every eigenvalue strictly positive for all finite parameter values.
- **Velocity-dependent coupling `C(q, q̇) q̇`:** Configurable cross-coupling gains `coriolis_j0_on_j6`, `coriolis_j2_on_j6`, and `coriolis_j6_on_j0`.
- **Gravity & bias `g(q)`:** Absorbed static bias `-static_bias` plus optional uncompensated `0.350 kg` peg moment on pitch joints `(J1, J3, J5)`.
- **Friction `τ_friction`:** Smooth Coulomb `c_j * tanh(q̇_j / ε)` + viscous damping `v_j * q̇_j`.
- **Actuator drive `τ_actuator`:** Saturated PD `clip(k_p (q_target - q) - k_d q̇, -τ_lim, +τ_lim)` evaluated at `physics_dt = 0.002 s` (`500 Hz`), `decimation = 5` (`100 Hz` control).

---

## 2. Explicit Parameter Provenance Separation

| Tier | Parameters | Source |
| --- | --- | --- |
| 1. Physically known | `DOF = 7`, Franka joint limits, `peg_mass_kg = 0.350` | Published Franka specs & `isaac_live_scene.py` |
| 2. Simulator config | `physics_dt = 0.002 s`, `decimation = 5`, robot `disable_gravity = True` | `isaac_live_scene.py:314–315, 439` |
| 3. Telemetry-estimated | Effective `stiffness`, `damping`, `static_bias`, `coulomb_friction` | Bounded nonlinear least squares on Smoke-22/24/26 |
| 4. Effective unmodeled | `coupling_j0_j2`, `coupling_j0_j6`, `coupling_j2_j6`, `coriolis_*` | Approximates missing URDF inertia/Coriolis coupling |

**Missing external dependencies (explicitly not fabricated):**
- Franka Panda URDF link inertia tensors (`M_urdf(q)`).
- Stock Isaac Lab v2.3.2 `FRANKA_PANDA_CFG` constants inside Modal image `im-wL9XuJayzChwRHFFcTmd43`.
- Live `joint_efforts_nm` and raw `100 Hz` `joint_vel` telemetry.
