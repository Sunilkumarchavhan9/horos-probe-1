# HOROS PROBE-1 — Phase 1 Parameter Identifiability Report

**Repository:** `Sunilkumarchavhan9/horos-probe-1`  
**Branch:** `research/probe1-coupled-dynamics-telemetry`  
**Base HEAD:** `15729ea507909b6c75e516f905ba9ab2490be950`  
**Status:** Offline analytical assessment grounded in audited simulator code and prior committed reports. Re-execution of empirical Jacobian/SVD diagnostics is `BLOCKED` pending Python 3.12 + original Smoke-22/24/26 artifacts.

---

## 1. Four-Tier Identifiability Classification

| Parameter / Quantity | Classification | Evidence / Reason |
| --- | --- | --- |
| `DOF = 7`, joint names & position limits | **Directly observed / known** | Published Franka Panda specs and `franka_peginhole_controller.py`. |
| `physics_dt = 0.002 s`, `decimation = 5`, robot `disable_gravity = True` | **Directly observed (code)** | Audited in `Research-003/src/probe1_3d/isaac_live_scene.py`. |
| Peg mass (`0.350 kg`), `FixedJoint` offset `(0, 0, 0.1334) m`, peg gravity default enabled | **Directly observed (code)** | Audited in `Research-003/src/probe1_3d/isaac_live_scene.py`. |
| Direct `q_target` drive write | **Directly observed (code)** | `trajectory_collector.py` writes `cmd_t[0, :7] = q_target` with no scaling. |
| Effective ratios `kp_eff = k_p / I_eff`, `kd_eff = k_d / I_eff`, `bias_eff = τ_bias / I_eff`, `coulomb_eff = τ_c / I_eff` | **Effective combinations only** | Without torque telemetry (`applied_torque`/`computed_torque`), numerator and denominator (`I_eff + armature`) cannot be separated. |
| `J1 / J3 / J5` pitch stiffness/damping (when unconstrained) | **Effective (partially identifiable)** | Prior report showed held-out RMSE `0.002–0.005 rad`, though `J4/J5` hit optimizer bounds (`kp = 300`). |
| `coupling_j0_j2`, `coupling_j0_j6`, `coupling_j2_j6`, `coriolis_*` | **Weakly / poorly identifiable from existing data** | Prior committed report recorded `Jacobian cond = 5,252.75` (full 3-run) and bound hits (`c06=0.800`, `c26=0.797` in Exp A; `cor_26=-14.99` in Exp B). |
| Physical `FRANKA_PANDA_CFG` `stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit` | **NOT identifiable without new measurement** | Defined inside the external Isaac Lab v2.3.2 image, not vendored locally, and not logged in Smoke-22/24/26. |
| Solver iteration counts (`position`/`velocity`) | **NOT identifiable without new measurement** | Inherited from PhysX/Isaac Lab defaults; not logged in Smoke-22/24/26. |
| Physical joint static/dynamic friction (separated from `I_eff` and `bias`) | **NOT identifiable without new measurement** | Requires torque + raw `100 Hz` velocity telemetry across excitation regimes. |
| Full URDF rigid-body inertia tensors `M_urdf(q)` | **NOT identifiable without new measurement** | Requires actual Franka Panda URDF/USD inertial properties. |

---

## 2. Why Smoke-26 `J0/J2/J6` Saturation & Counter-Motion Remain Unresolved

1. **Missing torque channel:** Smoke-22/24/26 recorded `joint_efforts_nm: UNAVAILABLE`, so we cannot tell whether the actuator hit `effort_limit` or whether internal drive damping/friction/constraint reaction opposed motion.
2. **No raw `100 Hz` joint velocity:** Finite-differencing `q_current` amplifies noise and obscures instantaneous velocity spikes and zero-crossings during friction/stiction transitions.
3. **No live `FRANKA_PANDA_CFG` dump:** Until `extract_actuator_config_snapshot` is executed in one owner-authorized read-only diagnostic run, physical actuator gains, armature, limits, and solver iteration counts remain unknown.

---

## 3. Minimum New Measurements Required to Unlock Physical Identification

Using the completed read-only `live_actuator_telemetry.py` (`probe1_actuator_telemetry_v1.1`):
1. One-time config snapshot: `actuator_type`, `drive_mode`, `stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`, `joint_names`, `solver_position_iteration_count`, `solver_velocity_iteration_count`, `disable_gravity`.
2. Synchronized `100 Hz` per-step signals: `raw_joint_positions_rad`, `raw_joint_velocities_rad_s`, `joint_accelerations_rad_s2` (if exposed), `applied_joint_efforts_nm`, `computed_joint_efforts_nm`, `joint_targets_rad`, `velocity_targets_rad_s`, `peg_tip_pos_m`, `cartesian_vel_m_s`, `contact_force_n`.
3. Actual Franka Panda URDF/USD link mass and inertia tensors for a physically grounded `M_urdf(q)` and Christoffel-consistent `C(q, q̇)`.

*Do not claim physical calibration until these measurements are captured and held-out validation demonstrates improved prediction.*
