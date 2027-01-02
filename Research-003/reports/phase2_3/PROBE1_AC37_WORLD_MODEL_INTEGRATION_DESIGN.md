# HOROS PROBE-1 — AC.37 World Model Integration Design (Workstream C)

**Date:** 2027-01-02  
**Status:** Design only — **NO training, NO dataset persistence (`TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`)**

## Verified `Research-002` Contract (`p4t1-contact-trajectory-v1`)
Source: `Research-002/experiments/contact_trajectory_contract/schema.py`
- **Strict observable channels (`OBSERVABLE_CHANNELS`, no appending):**
  `("commanded_velocity", "normal_force", "tangential_force", "tangential_displacement", "slip_speed")`
- **Strict forbidden privileged fields (`PRIVILEGED_FORBIDDEN_IN_OBSERVABLE`):**
  `("mu_static", "mu_kinetic", "stick_radius", "bristle_state", "bristle_deflection", "bristle_velocity")`

## Minimum `Research-003` → World-Model Evaluation Interface
| World-Model Slot | `Research-003` Source (500 Hz physics / 100 Hz control) | Privilege Separation |
|---|---|---|
| Robot observations | `q_rad`, `dq_rad_s`, `peg_tip_position_m`, `peg_root_quat_wxyz` | Observable |
| Action representation | `q_target_rad`, `commanded_cartesian_delta_m` (`commanded_velocity`) | Observable |
| Normal force (`N`, world) | `force_matrix_w` (`[1, 1, 4, 3]` summed + per-wall) | Observable |
| Friction force (`N`, world) | `friction_forces_w` (`[1, 1, 4, 3]` summed + per-wall) | Observable (new in AC.37P5/P6!) |
| Resultant linear force | `F_normal_world + F_friction_world` (no `net_forces_w` double-count) | Observable |
| Contact state & timing | `NO_CONTACT` / `CONTACT_SHELL_PAIR_ONLY` / `LOAD_BEARING_CONTACT`, monotonic `timestamp_ns` | Observable |
| Privileged labels | `static_friction`, `dynamic_friction`, `restitution`, `contact_offset_m`, exact hole offset | **Privileged sidecar ONLY** |
| Future-state target | Next-step `(peg_tip_position_m, normal_force, friction_force, contact_state)` | Evaluation target |
