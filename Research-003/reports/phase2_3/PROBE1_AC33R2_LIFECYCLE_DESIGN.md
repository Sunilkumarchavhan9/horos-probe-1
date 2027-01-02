# HOROS PROBE-1 — AC.33R2 Lifecycle Design

**Date:** 2027-01-02  
**Status:** Implemented in `IsaacLabFrankaBackend` (`phase21_episode_collector.py`)

## Ownership & Teardown Contract
1. **Explicit owner:** `start()` records `_owner_thread_id` under `_lifecycle_lock`.
2. **Single-flight serialization:** `_shutdown_in_progress` prevents concurrent teardown calls; concurrent callers immediately receive `shutdown_ok=False`, `shutdown_mode="SHUTDOWN_INCOMPLETE"`.
3. **Sticky idempotency:** `_shutdown_result` caches the first terminal shutdown outcome. Repeated calls after timeout or error return `already_shutdown=True` and **never** falsely report `shutdown_ok=True`.
4. **Deterministic ordering:** If `call_sim_ctx_stop=True`, `sim_ctx.stop()` runs before `sim_app.close()`. Even if `stop()` raises `BaseException`, `close()` is still attempted and both errors are preserved.
5. **Failure isolation:** Original execution/init exceptions propagate untouched while `shutdown()` captures teardown failures in `errors` and reports `shutdown_mode="SHUTDOWN_INCOMPLETE"`.
6. **Artifact independence:** Telemetry serialization and RPC transport failures are never conflated with simulator `shutdown_ok`.
7. **Worker observability:** Reports `owner_thread_id`, `shutdown_caller_thread_id`, `shutdown_exec_thread_id`, `cross_thread_teardown`, `worker_alive`, `call_sim_ctx_stop`, `shutdown_on_owner_thread`, `already_shutdown`, and `shutdown_attempt`.
