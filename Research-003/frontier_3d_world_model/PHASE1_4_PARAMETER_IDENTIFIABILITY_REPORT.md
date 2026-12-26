# HOROS PROBE-1 — Phase 1.4 Parameter Identifiability Report

**Status:** **`CALIBRATION_COMPLETED_WITH_IDENTIFIABILITY_LIMITATIONS`**

---

## 1. Jacobian Condition Numbers Across Folds

| Fit | Model D Coupled Cond # | Model C Per-Joint Cond # `[J0..J6]` |
| --- | ---: | --- |
| Full 3-run | **`5,306.45`** (`success=True`) | `[121.2, 166.1, 108.8, 470.1, 600.4, 347.8, 123.1]` *(from `calibrate_franka_7dof_plant.py`)* |
| Exp A (fit 22+24) | **`1,134.08`** | `[337.31, 976.79, 238.30, 483.15, 310.02, 317.16, 219.39]` |
| Exp B (fit 22+26) | **`952.84`** | `[129.72, 1070.23, 138.58, 436.98, 722.22, 427.88, 3356.95]` |
| Exp C (fit 24+26) | **`8,007.13`** | **`[7.52e11, 2013.98, 6.97e11, 438.61, 277.25, 337.53, 6.50e11]`** *(singular on `J0/J2/J6`)* |

---

## 2. Classification of Parameters

| Category | Parameters |
| --- | --- |
| **Directly observed (code/asset)** | `DOF=7`, joint limits, `physics_dt=0.002 s`, `decimation=5`, robot `disable_gravity=True`, peg `mass=0.350 kg` (`disable_gravity=False`). |
| **Effective combinations only** | `kp_eff`, `kd_eff`, `bias_eff`, `coulomb_eff` (cannot separate from `I_eff + armature` without torque telemetry). |
| **Weakly identifiable / bound-hit** | `cor_06` (`+14.97`, near `+15`), `cor_26` (`-15.00`, bound-hit), `J4 kp` (`299.9991`, bound-hit), `J4 kd` (`0.2`, bound-hit), `J5 kp` (`300.0`, bound-hit). |
| **Unidentifiable without new live capture** | Physical `FRANKA_PANDA_CFG` (`stiffness`, `damping`, `armature`, `effort_limit`, `velocity_limit`), `panda_hand` USD inertia, PhysX solver iterations, and physical joint friction. |
