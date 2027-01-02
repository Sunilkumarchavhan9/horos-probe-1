# HOROS PROBE-1 — AC.37 Owner Authorization Checklist

**Date:** 2027-01-02  
**Final Status:** **`READY_FOR_FIRST_CONTACT_OWNER_REVIEW`** *(NOT `READY_TO_EXECUTE`)*  
**Controls:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`

## Required Owner Decisions Before Any Live Contact Run
- [ ] Supply and approve explicit physical values for all `14` parameters in `PROBE1_AC37_PARAMETER_DECISION_MATRIX.md`.
- [ ] Confirm wiring `capture_before_shutdown()` into the live contact execution entrypoint before `sim_app.close()`.
- [ ] Freeze the final approved configuration and record its canonical SHA-256.
- [ ] Issue separate single-run authorization (`1 × L40S`, `im-wL9XuJayzChwRHFFcTmd43`, `retries=0`, `$1.00` client-side spend guard, `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`).
