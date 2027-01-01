# PROBE-1 — Baseline Input Compatibility

**Source inspected:** `Research-003/src/probe1_world_model/baselines_and_eval.py`

| Baseline | Exact Inputs | Outputs | Units | Assumptions / Key Finding |
|---|---|---|---|---|
| `constant_velocity` | `hist_q[-1]` `(7,)`, `hist_dq[-1]` `(7,)`, `dt_s=0.01` *(ignores `future_q_target`)* | `q_rad`, `dq_rad_s`, `peg_tip_pos_m`, `hole_rel_pos_m` `(H, *)` | `rad`, `rad/s`, `m` | Pure linear extrapolation clipped to Franka joint limits; no dynamics |
| `diagonal_effective` | `hist_q[-1]` `(7,)`, `hist_dq[-1]` `(7,)`, `future_q_target` `(H, 7)` | Same `(H, *)` | `rad`, `rad/s`, `m` | `CoupledFrankaPlant` with off-diagonal coupling & Coriolis forced to `0.0` |
| `coupled_effective` | `hist_q[-1]` `(7,)`, `hist_dq[-1]` `(7,)`, `future_q_target` `(H, 7)` | Same `(H, *)` | `rad`, `rad/s`, `m` | Uses default `CoupledFrankaPlantConfig()` — **identical** to `diagonal_effective` when uncalibrated |
| `lagrangian_franka` | `hist_q[-1]` `(7,)`, `hist_dq[-1]` `(7,)`, `future_q_target` `(H, 7)` | Same `(H, *)` | `rad`, `rad/s`, `m` | `FrankaRigidBodyDynamics(FrankaRigidBodyConfig())` open-loop rollout |

## Signal Compatibility Against Available Episodes
- **Joint positions (`q_rad`):** Available in all 5 raw episodes (`ep00`, `ep01`, `smoke_22/24/26`). Missing from tracked CSV summaries.
- **Joint velocities (`dq_rad_s`):** Native in `ep00`/`ep01`; finite-difference estimated (`ESTIMATED_FD_100HZ`) in `smoke_22/24/26`.
- **Joint targets (`q_target_rad`):** Available in all 5 raw episodes.
- **Peg-tip position (`peg_tip_pos_m`):** Computed via `compute_franka_7dof_peg_tip_fk_and_jacobian()` for all 4 baselines. Matches simulator `ep01` exactly (`0.0000 m`), **mismatches `ep00` (`0.3454 m` mean, `0.5227 m` max)** — indicating `ep00` simulator peg frame cannot be mixed with analytical FK targets.
- **Contact & force signals:** **None** of the 4 analytical baselines consume `contact_force_n` or `wrench_6d` (`wrench_6d` is `None` in all 5 episodes).
