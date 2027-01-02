# HOROS PROBE-1 — AC.34 Owner Decision Checklist

**Date:** 2027-01-02  
**Final Status:** **`READY_FOR_OWNER_AUTHORIZATION`** *(NOT `READY_TO_EXECUTE`)*  
**Controls:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`

## Remaining Blockers Requiring Explicit Owner Decisions
1. **`AC33R-D4` (Operational Blocker):** Authorize the separate **lifecycle-only** live test (`PROBE1_AC34_LIFECYCLE_QUALIFICATION_PROTOCOL.md`, `shutdown_on_owner_thread=True`, `0` contact steps, est. `< $0.03`).
2. **Strategy B vs `call_sim_ctx_stop=True`:** Confirm whether the lifecycle-only run tests `call_sim_ctx_stop=False` (current Strategy B default) first.
3. **14 Unapproved AC.32S Parameters:** Supply and approve explicit values for all 14 `null` parameters in `PROBE1_AC34_ENGINEERING_PARAMETER_DECISION_REGISTER.md` before any contact diagnostic config is frozen.
4. **Separate Single-Run Contact Authorization:** Only after `D4` closes and all 14 parameters are approved, issue a hash-bound authorization manifest for the first live contact qualification (`PROBE1_AC34_FIRST_CONTACT_QUALIFICATION_RUNBOOK.md`).
