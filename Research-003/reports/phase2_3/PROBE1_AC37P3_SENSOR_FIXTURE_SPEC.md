# HOROS PROBE-1 — AC.37P3 Minimal Sensor Fixture Specification

**Date:** 2027-01-02  
**Isolation:** Separate rigid-body fixture — **NO** Franka robot, **NO** peg insertion, **NO** changes to canonical PROBE-1 scene or configs.

## Six Defined Analytical Test Cases (`SENSOR_FIXTURE_CASES`)
1. `case_01_no_contact` — clearance > `contact_offset_m` (`0.001 m`) → `[0, 0, 0] N`.
2. `case_02_static_normal_contact` — known mass `m` resting under gravity → `|F_normal_z| = m * g` (`+Z`).
3. `case_03_controlled_normal_loading` — static mass + known downward `F_ext` → `m * g + F_ext`.
4. `case_04_controlled_tangential_friction` — loaded block dragged tangentially → `|F_friction_xy| ≈ μ_d * |F_normal_z|`.
5. `case_05_separation_after_contact` — lifted cleanly > `contact_offset_m` → returns to `[0, 0, 0] N`.
6. `case_06_multiple_filtered_wall_partners` — probe touching ≥ 2 named wall filters → preserves exact wall attribution.

## Contact-Shell Distinction (`classify_contact_state`)
- `CONTACT_SHELL_PAIR_ONLY`: pair generated within `contact_offset_m = 0.001 m` with `F = 0` and positive separation.
- `LOAD_BEARING_CONTACT`: `resultant_force_norm_n > load_threshold_n` (with signed separation tracked independently for penetration).
