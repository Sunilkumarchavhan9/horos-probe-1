# HOROS PROBE-1 — Phase 1 Coupled 7-DoF Franka Dynamics Design

**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-coupled-dynamics-telemetry`  
**Base HEAD:** `15729ea507909b6c75e516f905ba9ab2490be950`  
**Module:** `Research-003/src/probe1_3d/coupled_franka_plant.py`  
**Accepted Smoke-25 Controller:** `e6fe623991d75dbd87630bd0a3560fccd5a14315` (unchanged)  
**Model Classification:** Effective coupled articulation model (`CoupledFrankaPlant.is_physical_urdf_model = False`)

---

## 1. Mathematical Formulation

```text
M(q) q̈ + C(q, q̇) q̇ + g(q) + τ_friction(q̇) = τ_actuator(q, q̇, q_target)
```

### Mass Matrix `M(q)` (7×7, Symmetric Positive Definite by Construction)
```text
M(q) = diag(I_eff + armature) + Σ_{k ∈ {(0,2), (0,6), (2,6)}} (r_k r_k^T)
cfg_mod = 1 + 0.05 cos(q_1 - q_3)
```
For each coupling pair `(i, j)` with weight `w`, `s = sqrt(|w| · cfg_mod)`, `r_i = s`, and `r_j = +s` if `w ≥ 0` else `-s`. Because each coupling contribution is a rank-1 positive semidefinite outer product added to a strictly positive diagonal, `M(q)` is guaranteed symmetric (`M = M^T`) and positive definite (`λ_min > 0`) for all finite parameters and joint configurations.

### Velocity Cross-Coupling `C(q, q̇) q̇`
Effective linear velocity coupling approximating unmodeled inertial/Coriolis interactions on the `J0–J2–J6` subspace:
- `τ_c[6] += coriolis_j0_on_j6 * q̇_0 + coriolis_j2_on_j6 * q̇_2`
- `τ_c[0] += coriolis_j6_on_j0 * q̇_6`

**Known theoretical limitation:** This term is linear in `q̇` rather than quadratic with skew-symmetric `Ṁ - 2C`, so it does not enforce exact passivity/energy conservation when nonzero. A full URDF-derived rigid-body model (`M_urdf(q)` and Christoffel symbols) requires the Franka Panda URDF and link inertial tensors, which are not vendored in this repository.

### Gravity & Static Bias `g(q)`
- `g(q) = -static_bias` (absorbed effective bias).
- Optional uncompensated `0.350 kg` peg gravity moment on pitch joints `(J1, J3, J5)` scaled by `peg_gravity_gain` (`0.0` when absorbed into `static_bias`).

### Friction `τ_friction(q̇)`
```text
τ_friction(q̇) = coulomb_friction ⊙ tanh(q̇ / ε) + viscous_friction ⊙ q̇
```
Smooth `tanh` regularization avoids numerical chatter at zero velocity (`ε = max(friction_tanh_eps, 1e-4)`).

### Actuator Drive & Saturation `τ_actuator`
```text
τ_raw = stiffness ⊙ (q_target - q) - damping ⊙ q̇
τ_actuator = clip(τ_raw, -effort_limits, +effort_limits)
```
Returns both the saturated torque vector and per-joint boolean saturation mask (`|τ_act - τ_raw| > 1e-9`).

### Numerical Integration & Constraints
- **Integrator:** Deterministic semi-implicit (symplectic) Euler at `physics_dt_s = 0.002 s` (`500 Hz`), `decimation = 5` (`100 Hz` control period).
- **Per-substep clamping:**
  - `q̇_next = clip(q̇ + q̈ · dt, -velocity_limits, +velocity_limits)`
  - `q_next = clip(q + q̇_next · dt, FRANKA_JOINT_LOWER_RAD, FRANKA_JOINT_UPPER_RAD)`
- **Input validation:** Every vector input is validated finite (`NaN`/`Inf` raises `ValueError`); `q_targets` must have shape `(N, 7)`.
- **Outputs from `rollout_open_loop`:** `timestamp_s`, `q_rad`, `dq_rad_s`, `qdd_rad_s2`, `tau_act`, `saturated`, `saturated_per_joint`.

---

## 2. Units & Coordinate Conventions

| Quantity | Unit | Convention |
| --- | --- | --- |
| Joint ordering | — | `panda_joint1`..`panda_joint7` (`J0`..`J6`) |
| Joint position `q` | `rad` | Standard Franka Panda joint angles |
| Joint velocity `q̇` | `rad/s` | Time derivative of `q` |
| Joint acceleration `q̈` | `rad/s^2` | Time derivative of `q̇` |
| Torque / effort `τ` | `N*m` | Effective normalized units when physical actuator constants are unverified |
| Time `t`, `physics_dt_s` | `s` | Monotonic simulation time (`0.002 s` substep, `0.01 s` control step) |
| Peg mass | `kg` | `0.350 kg` (`isaac_live_scene.py`) |
| Gravity | `m/s^2` | `9.81 m/s^2` |
