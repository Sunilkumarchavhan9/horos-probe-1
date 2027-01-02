# HOROS PROBE-1 — AC.37P5 Force Reconstruction Report

**Date:** 2027-01-02

- **Formula:** `F_resultant_world = F_normal_world + F_friction_world` (world frame, Newtons `N`).
- **No double counting:** `net_forces_w` is intentionally **never** summed with `force_matrix_w` (verified by test setting `net_forces_w = [999, 999, 999]`).
- **Missing friction:** Never treated as `[0, 0, 0]`; `net_wall_friction_force_n` and `net_wall_resultant_force_n` remain `None`.
- **Torque / wrench:** Explicitly flagged `torque_available = False`, `wrench_6d_available = False`.
