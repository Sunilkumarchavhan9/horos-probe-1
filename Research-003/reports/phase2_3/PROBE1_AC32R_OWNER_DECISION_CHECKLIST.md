# HOROS PROBE-1 — AC.32R Owner Decision Checklist

**Date:** 2027-01-01  
**Current Gate Status:** **`READY_FOR_OWNER_DECISIONS`** *(NOT `READY_TO_EXECUTE`)*  
**Boundaries:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`

The owner must explicitly supply a decision for each item below before any runner wiring or live contact diagnostic can be authorized:

- [ ] **1. `contact_force_threshold_n`:** Confirm `0.5 N` or specify replacement (`REQUIRES_ENGINEERING_APPROVAL`).
- [ ] **2. `abort_force_threshold_n`:** Confirm `25.0 N` or specify replacement (`REQUIRES_ENGINEERING_APPROVAL`).
- [ ] **3. `descent_step_m` (`HIGH_RISK_AT_100HZ`):** Select approach speed (note: `0.0010 m/step = 0.10 m/s` matches `ep01`'s `-0.0989 m/s` impact that produced `496.850404 N`).
- [ ] **4. `max_below_rim_m`:** Confirm `0.0 m` (stop at `z = 0.035 m` rim) or specify allowed depth below rim.
- [ ] **5. `max_descent_steps`:** Confirm step cap coupled to chosen `descent_step_m` (to cover `0.008 m` hover-to-rim travel + settling margin).
- [ ] **6. `contact_hold_steps`:** Confirm `5` control steps (`50 ms`, `25` physics substeps @ `500 Hz`) or specify replacement.
- [ ] **7. `retract_clearance_m`:** Confirm `0.008 m` above rim (`z = 0.043 m`).
- [ ] **8. `descent_requires_fine_alignment`:** Confirm `false` (rim-touch sensor validation within `4.0 mm` coarse alignment) vs `true` (`0.2925 mm` bore entry).
- [ ] **9. Runner integration authorization:** Authorize wiring `FrankaContactTouchDiagnosticAC32` into `phase21_episode_collector.py` / `phase23p_single_episode_collector.py` behind an explicit `diagnostic_mode=True` flag (V1/V2/V2.1 untouched).
- [ ] **10. Fresh single-run live authorization:** Only *after* items 1–9 are resolved and hashed into a new frozen config, issue explicit authorization for one L40S run (`retries=0`, `$1.00` client-side guard, `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`).
