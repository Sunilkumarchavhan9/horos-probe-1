# HOROS PROBE-1 — AC.36R2 Lifecycle Implementation Review

**Date:** 2027-01-02  
**File:** `Research-003/src/probe1_world_model/phase21_episode_collector.py`  
**Verified SHA-256:** `AE435E976BC7CE06AEAA6FAD5B42F5F18AC6E558FC7495F9683EC8D1506CEC6C` *(unchanged)*

## Verified Settings for AC.36 Lifecycle-Only Run
- `shutdown_on_owner_thread=True` — supported; enforces owner-thread execution and rejects cross-thread callers fail-closed.
- `call_sim_ctx_stop=False` — Strategy B default preserved (skips `sim_ctx.stop()`, calls `sim_app.close()`).
- `shutdown_timeout_seconds=15.0` — preserved (no blind timeout bump).
- `retries=0` — enforced in authorization manifest.
- `_lifecycle_lock`, `_shutdown_in_progress`, sticky `_shutdown_result`, and `BaseException` handling remain intact.
