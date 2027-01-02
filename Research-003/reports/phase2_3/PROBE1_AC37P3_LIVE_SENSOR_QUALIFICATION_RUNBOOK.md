# HOROS PROBE-1 — AC.37P3 Live Sensor Qualification Runbook

**Date:** 2027-01-02  
**Authorization Manifest:** `Research-003/configs/phase23ac37p3_sensor_only_auth_manifest_inactive.json` (SHA-256 `8ED8BE258556CA9E3DE4372DCFF435E051EFA98EF52BBD376B6DC9E2FD6A12E7`, `authorized: false`)  
**Scope:** **`SENSOR_FIXTURE_ONLY`** (does **not** authorize Franka contact qualification).

## Procedure (When Separately Authorized)
1. Launch `im-wL9XuJayzChwRHFFcTmd43` on `1 × NVIDIA L40S` (`retries=0`, `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`).
2. Verify Isaac Lab commit `37ddf626871758333d6ed89cf64ad702aef127d0`, `track_friction_forces=True`, and `friction_forces_w` availability.
3. Run the 6 rigid-body fixture cases at `500 Hz` (`update_period=0.0`).
4. Serialize, flush, and SHA-256 hash artifacts via `capture_before_shutdown()` **before** owner-thread `sim_app.close()` (`call_sim_ctx_stop=False`, `15.0 s` timeout).
5. Verify `returncode=0`, `0` active containers, and independent artifact SHA-256.
