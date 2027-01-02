# HOROS PROBE-1 — AC.37P5 Owner Authorization Checklist

**Date:** 2027-01-02  
**Final Status:** **`READY_FOR_FOUR_WALL_SENSOR_QUALIFICATION_REVIEW`** *(NOT `READY_TO_EXECUTE`)*  
**Controls:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`

## Remaining Steps Before First Live Franka Contact
- [ ] Review AC.37P5 production `isaac_live_scene.py` integration (`track_friction_forces=True`, `friction_forces_w`, resultant linear force).
- [ ] Authorize a separate minimal live **4-wall** (`[1, 1, 4, 3]`) sensor check to verify multi-wall attribution & contact buffer capacity.
- [ ] Review AC.37P4 shutdown traceback (`_app_control_on_stop_handle_fn -> self.render() -> TimeoutError`).
- [ ] Supply explicit values for the `14` Franka contact parameters before any robot contact experiment.
