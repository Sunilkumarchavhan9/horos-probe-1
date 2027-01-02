# HOROS PROBE-1 — AC.37P3 Owner Review Checklist

**Date:** 2027-01-02  
**Final Status:** **`READY_FOR_SENSOR_QUALIFICATION_OWNER_REVIEW`** *(NOT `READY_TO_EXECUTE`)*  
**Controls:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`

## Remaining Decisions
- [ ] Review gap finding: `isaac_live_scene.py` currently does **not** set `track_friction_forces=True`, does **not** read `friction_forces_w`, and does **not** set `max_contact_data_count_per_prim`.
- [ ] Authorize the separate **sensor-only** live fixture run (`phase23ac37p3-sensor-fixture-01`, `PROBE1_AC37P3_LIVE_SENSOR_QUALIFICATION_RUNBOOK.md`) to verify Isaac Lab `2.3.2` normal + friction semantics under Isaac Sim `5.1.0`.
- [ ] Keep all `14` Franka contact parameters `null` / `UNAPPROVED` until separately approved.
