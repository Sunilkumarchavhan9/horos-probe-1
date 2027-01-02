# HOROS PROBE-1 — AC.33R2 Shutdown Root-Cause Report

**Date:** 2027-01-02  
**Defect:** `AC33R-D4` (`SHUTDOWN_INCOMPLETE`, `15.007 s`, `returncode=1`)  
**D4 Closure Assessment:** **OPEN OPERATIONAL BLOCKER FOR AC.34** *(offline structural defects fixed; live Isaac Sim 5.1.0 teardown hang cannot be verified resolved without an owner-authorized live run)*

## Key Evidence-Backed Correction to AC.33R1
- In `IsaacLabFrankaBackend.__init__()` (`phase21_episode_collector.py:338`), **`call_sim_ctx_stop` defaults to `False`** (Phase 2.3J **Strategy B** shutdown, enforced by `test_default_shutdown_strategy_b_skips_sim_ctx_stop_and_closes_app()`).
- In AC.27 (`task-3652`) and AC.31 (`task-3837`), `stop_duration_seconds = null` was **not** caused by a hang inside `sim_ctx.stop()` — `sim_ctx.stop()` was deliberately **skipped**.
- The `15.007 s` timeout occurred inside **`sim_app_ref.close()`** invoked on the background `daemon=True` thread `isaac-sim-shutdown`, leaving `close_duration_seconds = null`.

## Verified vs Unverified Causes
| Hypothesis | Evidence Status | Notes |
|---|---|---|
| Strategy B skips `sim_ctx.stop()`, hangs in `sim_app.close()` | **CONFIRMED BY CODE** | `call_sim_ctx_stop=False` default; no caller passes `True` |
| Cross-thread / non-owner teardown hazard | **PLAUSIBLE / UNVERIFIED LIVE** | `start()` creates `SimulationApp` on main/owner thread; `shutdown()` calls `close()` on a `daemon=True` worker thread |
| No lock / sticky failure state in `shutdown()` | **CONFIRMED & FIXED** | Prior code allowed concurrent/repeated calls after timeout to falsely return `shutdown_ok=True` |
| `KeyboardInterrupt` / `BaseException` unhandled in wait | **CONFIRMED & FIXED** | Prior `except (Exception, SystemExit)` did not capture `BaseException` |
| Actual Omniverse/Carb/CUDA/Vulkan deadlock inside `sim_app.close()` | **UNVERIFIED OFFLINE** | Requires installed live Isaac Sim 5.1.0 runtime under AC.34 authorization |

## No Blind Timeout Increase
`DEFAULT_SHUTDOWN_TIMEOUT_SECONDS` remains **`15.0 s`**.
