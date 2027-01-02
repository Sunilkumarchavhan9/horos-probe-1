# HOROS PROBE-1 — AC.37P5 Shutdown Timeout Investigation

**Date:** 2027-01-02  
**Classification:** **TIMEOUT-INTERRUPTED EXIT (`returncode=0`, NOT fully graceful close)**

## Observed Live Evidence
- **AC.36 (no `sim_ctx.reset()` / no stepping):** `sim_app.close()` exited in `< 1.0 s` (`11.221 s` total, no timeout).
- **AC.37P4 (initialized + stepped scene):** `15.0 s` `SIGALRM` fired inside:
  `simulation_context.py:252 -> _app_control_on_stop_handle_fn() -> self.render() -> torch.cuda.set_device(self.device) -> TimeoutError`
- **Outcome separation:**
  - Graceful application close: **NO** (`SIGALRM` fired at `15.0 s`)
  - Timeout-handler execution: **YES** (`TimeoutError` raised & caught inside Kit stop callback)
  - Process exit: **`0`**
  - Container termination: **YES** (`0` active containers, app `stopped`)
  - Artifact integrity: **VERIFIED** (`payload_sha256` captured & `fsync`ed **before** `sim_app.close()`)

**No blind timeout increase applied.** Future work can investigate clearing/bypassing the `self.render()` stop-callback under headless physics-only mode when separately authorized.
