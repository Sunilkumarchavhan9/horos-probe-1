# HOROS PROBE-1 — AC.37P4 Sensor-Only Execution Report

**Date:** 2027-01-02  
**Diagnostic ID:** `phase23ac37p3-sensor-fixture-01`  
**Execution Status:** **NOT EXECUTED — STOPPED FAIL-CLOSED**

## Pre-Launch Blocker
Separate explicit owner authorization has **not** been issued for `phase23ac37p3-sensor-fixture-01`.  
Manifest `phase23ac37p3_sensor_only_auth_manifest_inactive.json` (SHA-256 `8ED8BE258556CA9E3DE4372DCFF435E051EFA98EF52BBD376B6DC9E2FD6A12E7`) remains **`"authorized": false`**, with `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0`.

## Verified Pre-Launch Baseline
- Branch / HEAD: `research/probe1-p23-live-isaac-qualification` / `03f726194a9dbdbc606efef643f758d95ce4ac9c`
- Image: `im-wL9XuJayzChwRHFFcTmd43` (`1 × NVIDIA L40S`, Isaac Sim `5.1.0`, Isaac Lab `2.3.2`)
- `contact_sensor_ac37p3.py`: `2F1C9AD7B37964F9147B5A9641CB878580354931883401F289C90D0E278CE790`
- `phase23ac37_pre_shutdown_capture.py`: `69A6FB6D8D5E382E7555893B0392EC64744CC97D9F3794C5FDEF0D7F172B57BF`
- `phase21_episode_collector.py`: `AE435E976BC7CE06AEAA6FAD5B42F5F18AC6E558FC7495F9683EC8D1506CEC6C`
- Offline regression baseline: `703 passed, 8 skipped in 67.26s`
