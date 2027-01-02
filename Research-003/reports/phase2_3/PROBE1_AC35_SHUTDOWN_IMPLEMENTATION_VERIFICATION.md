# HOROS PROBE-1 — AC.35 Shutdown Implementation Verification

**Date:** 2027-01-02  
**Primary File:** `Research-003/src/probe1_world_model/phase21_episode_collector.py`  
**Verified SHA-256:** `AE435E976BC7CE06AEAA6FAD5B42F5F18AC6E558FC7495F9683EC8D1506CEC6C` *(unchanged since AC.33R2)*

## Verification Checklist (10/10 Confirmed Offline)
1. **Simulator app ownership:** Recorded in `_owner_thread_id` during `start()` under `_lifecycle_lock`.
2. **Worker-thread ownership:** Default daemon thread `isaac-sim-shutdown` tracked via `_shutdown_worker` (`worker_alive` reported).
3. **Shutdown invocation thread:** Reported in `shutdown_caller_thread_id`, `shutdown_exec_thread_id`, `cross_thread_teardown`.
4. **Application close semantics:** Strategy B default (`call_sim_ctx_stop=False`) skips `sim_ctx.stop()` and calls `sim_app.close()`.
5. **Shutdown ordering:** When `call_sim_ctx_stop=True`, `sim_ctx.stop()` executes before `sim_app.close()`; `close()` still runs if `stop()` fails.
6. **Thread termination:** `closer.join(timeout=15.0)` checks `is_alive()` and records `worker_alive=True` on hang.
7. **Exception propagation:** `BaseException` captured inside `stop()`, `close()`, and wait; original execution exceptions preserved.
8. **Concurrent shutdown prevention:** `_shutdown_in_progress` immediately returns `shutdown_ok=False` / `SHUTDOWN_INCOMPLETE`.
9. **Repeated shutdown behavior:** Sticky `_shutdown_result` returns `already_shutdown=True` and never converts failure/timeout into `shutdown_ok=True`.
10. **Cleanup failure & artifact independence:** Artifact/RPC serialization status is structurally separate from `shutdown_ok`.

## `AC33R-D4` Status
**OPEN OPERATIONAL BLOCKER.** Offline hardening is verified, but the historical live `15.007 s` hang inside `sim_app.close()` cannot be declared resolved without an owner-authorized live Isaac Sim 5.1.0 lifecycle-only run.
