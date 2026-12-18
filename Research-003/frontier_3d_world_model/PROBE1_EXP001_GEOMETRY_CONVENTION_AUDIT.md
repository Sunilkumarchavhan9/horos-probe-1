# PROBE-1 EXP-001 — Geometry Convention Audit

**Inspected Functions:** `compute_peg_tip_pos_w()`, `compute_peg_geometry_metrics()` (`Research-003/src/probe1_3d/isaac_live_scene.py`)  
**Empirical Reference:** Live Smoke-10 HDF5 (`ep_pilot_0000.h5`, Modal L40S, Isaac Sim 5.1.0 / Isaac Lab 2.3.2)

---

## 1. Verified Conventions

- **Quaternion Convention:** `wxyz` (`[w, x, y, z]`), matching Isaac Lab `root_quat_w` / `body_state_w[:, 3:7]` and `_quat_wxyz_to_rotmat()`.
- **Peg Local Axis & Tip Direction:** Peg cylinder (`length_m = 0.060`) is centered at `obj_pos_m` with local `+Z` aligned with `panda_hand` local `+Z`. In Smoke-10 frame 0, `ee_quat_wxyz = [0.00110, 0.99998, 0.00537, -0.00328]` (~180° around X), so local `+Z` points downward in world `-Z`:
  - `ee_pos_m` = `[0.34137, 0.00023, 0.36380]`
  - `obj_pos_m` (peg center) = `[0.34050, -0.00007, 0.23040]` (`0.36380 - 0.13340`)
  - `peg_tip_pos_m` = `[0.34030, -0.00014, 0.20040]` (`0.23040 - 0.03000`)
- **Hole-Mouth Coordinate & Insertion-Depth Sign:** `hole_mouth_pos_m = [0.50, 0.0, 0.035]`. `insertion_depth_m = hole_mouth_z - peg_tip_z`, which is **negative** above the hole entrance (Smoke-10 frame 9: `-0.124544 m`, `12.45 cm` above entrance) and **positive** inside the `0.035 m` hole.
- **Note:** Synthetic orientation tests (`test_peg_tip_orientations_upright_downward_and_rotated`) verify mathematical rotation conventions only and are not treated as evidence of live insertion.
