# HOROS PROBE-1 — AC.33 Owner Review Checklist

**Date:** 2027-01-01  
**Final Gate Status:** **`READY_FOR_OWNER_REVIEW`** *(NOT `READY_TO_EXECUTE`)*  
**Mandatory Restrictions:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`

- [ ] Review all 14 `null` parameters in `PROBE1_AC33_OWNER_DECISION_REGISTER.md` and supply explicit approved values.
- [ ] Review the 10 ms legacy `v1.0` force-report lag vs `500 Hz` `v1.1` substep capture mitigation in `PROBE1_AC33_CONTACT_DETECTION_LATENCY_REVIEW.md`.
- [ ] Approve wiring `probe1_ac33_ac32s_contact_touch_v1.0` into the live runner strictly behind `diagnostic_mode=True` with zero implicit fallback.
- [ ] Issue a separate, fresh single-run live authorization bound to the final frozen config SHA-256 (`1 x L40S`, `retries=0`, `$1.00` client-side spend guard).
