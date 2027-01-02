# HOROS PROBE-1 — AC.37P3 Normal & Friction Force Pipeline

**Date:** 2027-01-02  
**Module:** `Research-003/src/probe1_3d/contact_sensor_ac37p3.py` (SHA-256 `2F1C9AD7B37964F9147B5A9641CB878580354931883401F289C90D0E278CE790`)

## Complete Linear Force Accounting
- `F_resultant_world = F_normal_world + F_friction_world` (world frame, `N`, all 4 wall filters preserved independently).
- **Never** substitutes `force_matrix_w` for total resultant force.
- **Never** treats missing `friction_forces_w` as zero friction — fails closed with `status = "INCOMPLETE_FORCE_TELEMETRY"`.
- Explicitly records `torque_available = False` and `wrench_6d_available = False`.
- Preserves existing `isaac_live_scene.py` untouched (zero regression to historical baselines).
