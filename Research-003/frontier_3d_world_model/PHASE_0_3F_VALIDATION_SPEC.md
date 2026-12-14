# HOROS PROBE-1 — Phase 0.3F Validation Specification

**Authoritative Module:** `Research-003/src/probe1_3d/phase03f_qualification.py`

---

## 1. Allowed Check & Report Statuses
- `PASS`, `FAIL`, `NOT_VERIFIED`, `NOT_IMPLEMENTED`, `BLOCKED_BY_APPROVAL`
- Precedence: `BLOCKED_BY_APPROVAL` > `FAIL` > `NOT_VERIFIED` / `NOT_IMPLEMENTED` > `PASS`.
- `NOT_VERIFIED` is never converted into `PASS`.

## 2. Required Check Record Fields
Every `Phase03FCheckResult` contains:
- `check_name`
- `status`
- `expected_behavior`
- `actual_observation`
- `evidence_location`
- `runtime_metadata`
- `failure_reason` (when applicable)

## 3. Franka, Grasp, Vulkan/RTX, & Physics Validation Rules
- `EXPECTED_PANDA_ARM_JOINTS`: `panda_joint1..7` exact ordering.
- Observed joint motion requires `max(|q_measured[:7] - q_initial[:7]|) >= 1e-4` rad with finite velocities.
- `PegGraspPrepSpec`: `finger_open_width_m > peg_diameter_m > finger_closed_width_m > 0` and `kinematic_init_is_physical_grasp == False`.
- `probe_vulkan_and_rtx_runtime`: requires `vulkaninfo` rc=0, NVIDIA device/driver match, and `rtx_rendering_verified == True` (filesystem ICD checks are never sufficient).
- `validate_physics_behavior`: requires `rigid_bodies_initialized == True`, gravity drop `>= 1e-3` m, no tunneling below `table_top_z - max_penetration_m`, and finite velocities.
