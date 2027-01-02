# HOROS PROBE-1 — AC.37P1 Alignment Feasibility Report

**Date:** 2027-01-02  
**Status:** **`descent_requires_fine_alignment = true` RETAINED** *(recommended safety policy; subject to owner review)*

## Exact Verified Geometry (`isaac_live_scene.py`)
- `peg_radius_m` = **`0.010 m` (`10.00 mm`)**
- `hole_radius_m` = **`0.01045 m` (`10.45 mm`)**
- `radial_clearance_m` = `hole_radius_m - peg_radius_m` = **`0.00045 m` (`0.45 mm`)**
- `fine_alignment_clearance_fraction` = `0.65`
- `fine_alignment_threshold_m` = `0.65 × 0.00045` = **`0.0002925 m` (`0.2925 mm`)**
- `contact_offset_m` = **`0.001 m` (`1.00 mm`)** *(2.22× larger than geometric radial clearance!)*
- `rest_offset_m` = `0.0 m`

## Comparability & Feasibility Assessment
- **Live AC.31 best radial alignment error:** **`0.000865 m` (`0.865 mm`)** — **2.96× above** `fine_alignment_threshold_m` (`0.2925 mm`).
- **Comparability:** Both values are Euclidean XY distance in world frame from `peg_tip_position_m` to `hole_mouth` (`math.hypot(hole_rel_pos[0], hole_rel_pos[1])`). They are **directly comparable**.
- **Convergence implication:** In AC.31, the controller only ran `50` alignment frames while holding `approach_hover_clearance_m = 0.040 m` (`target_altitude_m = 0.075 m`) and terminated at step `260` with `radial_err = 9.138 mm` (after touching `0.865 mm` transiently during approach). Sustained convergence to `≤ 0.2925 mm` is **not yet demonstrated live**.
- **Recommendation:** **Do NOT loosen `fine_alignment_threshold_m`.** Keep `descent_requires_fine_alignment = true` for the recommended insertion/safety policy, or require an explicit owner decision if the first diagnostic specifically targets an intentional rim touch to validate `force_matrix_w` under load.
