# HOROS PROBE-1 — AC.37 Shutdown Root-Cause Report (Workstream B)

**Date:** 2027-01-02  
**Status:** **ROOT CAUSE IDENTIFIED LIVE — NO BLIND TIMEOUT INCREASE**

## Exact Live Stack Traces (Both Caught by `15.0 s` `SIGALRM`)
- **AC.37P4 (`ap-tQTcUk8eYNn5LBvOrAwWzT`):**
  `simulation_context.py:252 -> _app_control_on_stop_handle_fn() -> self.render() -> torch.cuda.set_device(self.device) -> TimeoutError`
- **AC.37P6 Run 02 (`ap-niNCOE3vfrLPSovaDzPNvq`):**
  `simulation_context.py:252 -> _app_control_on_stop_handle_fn() -> while not omni.timeline.get_timeline_interface().is_playing(): -> TimeoutError`

## Root Cause
When `SimulationContext` has been initialized and stepped (`sim_ctx.reset()` + `sim_ctx.step()`), calling `sim_app.close()` triggers Isaac Lab's registered stop event callback **`SimulationContext._app_control_on_stop_handle_fn()`** (`simulation_context.py:252`, `1028–1029`), which **busy-waits in `while not omni.timeline.get_timeline_interface().is_playing(): self.render()`** during teardown!
- In **AC.36** (`sim_ctx.reset()` never called) and **AC.37P6 Run 01** (errored before `sim_ctx.reset()`), that callback never blocked and `sim_app.close()` exited in `< 1.0 s`.
- In **AC.37P4** and **AC.37P6 Run 02**, it spun for `15.0 s` until `SIGALRM` raised `TimeoutError`, after which Kit exited `0` and Modal stopped the container cleanly (`0` active containers).
- **Mitigation already verified:** Pre-shutdown artifact serialization (`phase23ac37_pre_shutdown_capture.py`) saved **100%** of telemetry and SHA-256 integrity before `sim_app.close()` ran.
- **Clean code fix (NOT applied yet — test only when authorized):** Unregister or disable `SimulationContext._app_control_on_stop_handle_fn` (or `clear_instance()` / detach the stop subscriber) before `sim_app.close()` in headless physics-only mode.
