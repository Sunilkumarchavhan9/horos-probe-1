# HOROS PROBE-1 — AC.33R2 Thread Ownership Analysis

**Date:** 2027-01-02  
**Source:** `Research-003/src/probe1_world_model/phase21_episode_collector.py` (`IsaacLabFrankaBackend`)

## Lifecycle & Thread Affinity Map
1. **Initialization (`start()`):** Runs on caller (owner) thread. Records `_owner_thread_id = threading.get_ident()`. Creates `AppLauncher`, `sim_app`, `sim_ctx`, `InteractiveScene`, USD attachment, Franka articulation, and controller.
2. **Execution (`reset_episode()`, `step_control()`):** Runs on the owner thread.
3. **Teardown (`shutdown()`):**
   - **Default mode (`shutdown_on_owner_thread=False`):** Preserves Strategy B (`call_sim_ctx_stop=False`) and spawns `threading.Thread(name="isaac-sim-shutdown", daemon=True)` for bounded wait (`15.0 s`). Records `cross_thread_teardown = True` when execution thread differs from `_owner_thread_id`.
   - **Opt-in owner-thread mode (`shutdown_on_owner_thread=True`):** Refuses cross-thread teardown fail-closed (`ownership violation`, `shutdown_ok=False`) and executes `stop()` (if enabled) + `close()` directly on `_owner_thread_id` with `cross_thread_teardown = False`.

## Uncertainty Statement
Authoritative Isaac Sim 5.1.0 / Kit / Carb runtime docs are not installed in this offline Windows environment; therefore whether moving `sim_app.close()` to the owner thread resolves the live `15.007 s` hang **cannot** be confirmed without a live AC.34 diagnostic.
