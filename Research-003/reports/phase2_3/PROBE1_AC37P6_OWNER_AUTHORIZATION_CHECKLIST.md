# HOROS PROBE-1 — AC.37P6 Owner Authorization Checklist

**Date:** 2027-01-02  
**Final Status:** **`READY_FOR_FOUR_WALL_LIVE_AUTHORIZATION`** *(NOT launched)*  
**Controls:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`

## Authorization Required Before Launching `phase23ac37p6-four-wall-sensor-01`
- [ ] Explicitly authorize **one** isolated `FOUR_WALL_SENSOR_FIXTURE_ONLY` run (`0` Franka robot, `0` peg insertion, `0` retries, `0` training, `0` persistence).
- [ ] Supply explicit client-side max spending guard USD (left `null` in `phase23ac37p6_four_wall_auth_manifest_inactive.json` — not invented).
- [ ] Confirm existing image `im-wL9XuJayzChwRHFFcTmd43` (`1 × L40S`, `300 s` max runtime, `15.0 s` shutdown timeout).

**AC.38 NOT started.** Zero launches, zero GPUs allocated, `$0.00` spent, zero commits/pushes.
