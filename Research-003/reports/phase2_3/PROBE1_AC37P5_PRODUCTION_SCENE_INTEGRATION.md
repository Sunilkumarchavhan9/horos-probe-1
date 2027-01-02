# HOROS PROBE-1 — AC.37P5 Production Scene Integration

**Date:** 2027-01-02  
**Modified File:** `Research-003/src/probe1_3d/isaac_live_scene.py` (`769E5CF6...` → `E160CF92941955BA29AC62AA2249DD58E100A7385F11085A26BD8CE332A7C7B7`)

## Changes Implemented
1. Enabled **`track_friction_forces=True`** on `peg_contact_cfg` (`ContactSensorCfg`) while preserving all 4 wall filter prim paths, `update_period=0.0`, and `history_length=1`.
2. Extended `extract_filtered_peg_wall_contact_force()` to read `ContactSensor.data.friction_forces_w` alongside `force_matrix_w`, preserving backward compatibility (`require_friction=False` default) while failing closed on missing/mismatched/NaN friction data when `require_friction=True`.
3. Computed per-wall and net resultant linear force (`F_normal_world + F_friction_world`) **only** when both streams are present and shape-matched (`[1, 1, 4, 3]`).
4. Explicitly reported `torque_available = False` and `wrench_6d_available = False`.
5. No changes to robot controller, geometry, or canonical contact parameters. `max_contact_data_count_per_prim` is left unset (not invented) pending live 4-wall manifold observation.
