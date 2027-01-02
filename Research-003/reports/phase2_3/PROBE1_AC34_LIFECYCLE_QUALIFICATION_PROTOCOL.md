# HOROS PROBE-1 — AC.34 Lifecycle Qualification Protocol (Lifecycle-Only)

**Date:** 2027-01-02  
**Scope:** **LIFECYCLE-ONLY** (`NO` robot contact trajectory, `NO` training, `NO` checkpoint, `NO` dataset persistence, `NO` contact qualification, `NO` automatic retry, `NO` blind timeout increase).  
**Status:** Design ready for separate owner authorization (**NOT executed**).

## Objective
Resolve `AC33R-D4` empirically by testing whether `sim_app.close()` completes cleanly on the simulator-owning thread under Isaac Sim 5.1.0 on Modal L40S.

## Resource & Safety Limits
- **GPU:** `1 × NVIDIA L40S`
- **Image:** `im-wL9XuJayzChwRHFFcTmd43` (Path A; stop if rejected, no rebuild)
- **Max duration:** `300 s` | **Startup timeout:** `180 s` | **Shutdown timeout:** `15.0 s` (unchanged)
- **Retries:** `0` | **Client-side spend guard:** `$0.25` (est. `< $0.03`)
- **Controls:** `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`, `EXECUTION_AUTHORIZED=0` (separate scope token required)

## Execution Sequence
1. Verify repository HEAD (`03f726194a9dbdbc606efef643f758d95ce4ac9c`) and `phase21_episode_collector.py` SHA-256 (`AE435E976BC7CE06AEAA6FAD5B42F5F18AC6E558FC7495F9683EC8D1506CEC6C`).
2. Start `IsaacLabFrankaBackend(headless=True, shutdown_on_owner_thread=True, call_sim_ctx_stop=False, shutdown_timeout_seconds=15.0)`.
3. Verify `owner_thread_id == threading.get_ident()`. Execute `0` contact steps (neutral startup only).
4. Call `shutdown()` directly on the owner thread; record `shutdown_ok`, `shutdown_timed_out`, `shutdown_mode`, `stop_duration_seconds`, `close_duration_seconds`, `cross_thread_teardown`, `worker_alive`, `last_stage`, `errors`, and process return code.
5. Confirm Modal container list empty and app `stopped`.

## Success / Failure Criteria
- **PASS:** `shutdown_ok=True`, `shutdown_timed_out=False`, `shutdown_mode="GRACEFUL"`, `cross_thread_teardown=False`, `worker_alive=False`, `returncode=0`, zero leaked Modal containers.
- **FAIL:** Any timeout (`> 15.0 s`), nonzero return code, `ownership violation`, or exception. Retain `AC33R-D4` as open; do **not** retry automatically.
