# HOROS PROBE-1 — AC.37P6 Four-Wall Fixture Specification

**Date:** 2027-01-02  
**Isolation:** Rigid-body probe + 4 named hole walls (`wall_pos_x`, `wall_neg_x`, `wall_pos_y`, `wall_neg_y`) — **NO** Franka robot, **NO** insertion controller.

## Planned Live Test Sequence (`500 Hz`, `dt = 0.002 s`, `update_period = 0.0`)
1. `case_00_no_contact` — centered with clearance > `contact_offset_m` (`0.001 m`) → `[0, 0, 0]` on all 4 filters.
2. `case_01_wall_pos_x` — push probe with known `+X` force against `wall_pos_x` → expect index `0` nonzero (`-X` normal), indices `1..3 = 0`.
3. `case_02_wall_neg_x` — push probe with known `-X` force against `wall_neg_x` → expect index `1` nonzero (`+X` normal), others `0`.
4. `case_03_wall_pos_y` — push probe with known `+Y` force against `wall_pos_y` → expect index `2` nonzero (`-Y` normal), others `0`.
5. `case_04_wall_neg_y` — push probe with known `-Y` force against `wall_neg_y` → expect index `3` nonzero (`+Y` normal), others `0`.
6. `case_05_tangential_friction` — drag probe tangentially along `wall_pos_x` under known normal load → expect nonzero `friction_forces_w` at index `0` opposing slip.
7. `case_06_simultaneous_corner_contact` — push probe diagonally into `+X/+Y` corner → expect indices `0` and `2` both nonzero simultaneously, indices `1` and `3 = 0`.
8. `case_07_separation` — return to center → all 4 filters return to `[0, 0, 0]`.
