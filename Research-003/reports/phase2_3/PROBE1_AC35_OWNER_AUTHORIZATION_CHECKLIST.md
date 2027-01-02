# HOROS PROBE-1 — AC.35 Owner Authorization Checklist

**Date:** 2027-01-02  
**Final Status:** **`READY_FOR_OWNER_LIFECYCLE_AUTHORIZATION`** *(NOT `READY_TO_EXECUTE`)*  
**Controls:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`

## Separate Lifecycle-Only Authorization Required
- [ ] Approve `phase23ac35-isaac510-lifecycle-01` (`PROBE1_AC35_EXECUTION_AUTHORIZATION_MANIFEST.json`, `LIFECYCLE_ONLY`, `0` contact steps, `shutdown_on_owner_thread=True`, `call_sim_ctx_stop=False`, `15.0 s` shutdown timeout, `retries=0`, `$0.25` client-side spend guard).
- [ ] Run from an environment with authenticated `modal` CLI (local `.venv-torch` does not have `modal` or Isaac Sim 5.1.0).
- [ ] Acknowledge `14 / 14` contact parameters remain `null` / `UNAPPROVED` (independent of lifecycle-only scope).
