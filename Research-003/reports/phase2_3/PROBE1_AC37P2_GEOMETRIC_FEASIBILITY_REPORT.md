# HOROS PROBE-1 — AC.37P2 Geometric Feasibility Report

**Date:** 2027-01-02  
**Primary Source:** `Research-003/src/probe1_3d/isaac_live_scene.py` (`lines 57`, `76`, `375–377`, `502–506`)

## Exact Source Usage of `contact_offset_m`
- `contact_offset_m = 0.001 m` (`1.00 mm`) is passed to **`sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.001, rest_offset=0.0)`** and shared by the table, peg, and all 4 hole walls.
- It is **PhysX's isotropic contact-detection shell distance** — **NOT** a radial-only offset and **NOT** a reduction in the rigid resting geometry (`rest_offset_m = 0.0 m`).
- Because `contact_offset_m (1.00 mm) > radial_clearance_m (0.45 mm)`, PhysX activates speculative contact generation on the walls whenever the peg nears the hole opening; whether this causes spurious force transients at `z = 0.035 m` **must be verified live**.

## Verified Dimensions & Alignment Policy
- `peg_radius_m` = `0.01000 m` | `hole_radius_m` = `0.01045 m` | `radial_clearance_m` = `0.00045 m`
- `fine_alignment_threshold_m` = `0.0002925 m` (`0.65 × 0.00045 m`)
- AC.31 best live radial error = `0.000865 m` (`2.96×` above `0.0002925 m`)
- **Policy retained:** **`descent_requires_fine_alignment = true`** (alignment guard NOT weakened).
