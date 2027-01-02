# HOROS PROBE-1 — AC.33R1 D4 Shutdown Investigation

**Date:** 2027-01-02  
**Defect:** `AC33R-D4` — **RETAINED AS OPERATIONAL BLOCKER FOR AC.34** *(read-only investigation; no live Isaac Sim run)*

## Root-Cause Code Finding (`phase21_episode_collector.py:1091–1129`)
- `IsaacLabFrankaBackend.shutdown()` invokes `sim_ctx_ref.stop()` and `sim_app_ref.close()` inside a **background daemon thread** (`threading.Thread(target=_do_shutdown, name="isaac-sim-shutdown", daemon=True)`) and joins for `self.shutdown_timeout_seconds` (`15.0 s`).
- In AC.27 and AC.31 live runs, **`stop_duration_seconds = null` AND `close_duration_seconds = null`** at `15.007 s`, proving execution blocked inside `sim_ctx.stop()` before its `finally:` block ever completed.
- Calling Omniverse / Isaac Sim / Carb teardown APIs from a **non-main thread** is a well-known GIL / CUDA / Vulkan deadlock hazard.
- Because the thread is `daemon=True`, process exit (`returncode=1`) abandons the thread mid-teardown without confirming resource release.
- **No blind timeout increase was applied.** Resolving D4 requires a controlled live teardown test (e.g., executing `sim_ctx.stop()` / `sim_app.close()` on the main thread) under separate AC.34 owner authorization.
