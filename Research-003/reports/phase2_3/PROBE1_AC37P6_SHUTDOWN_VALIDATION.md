# HOROS PROBE-1 — AC.37P6 Shutdown Validation

**Date:** 2027-01-02

- AC.37P4 live timeout evidence preserved honestly: `15.0 s` `SIGALRM` fired inside `_app_control_on_stop_handle_fn() -> self.render() -> torch.cuda.set_device(self.device)` (`returncode=0`, `0` active containers, artifact SHA-256 verified before close).
- Pre-shutdown capture (`capture_before_shutdown()`) guarantees `100%` telemetry persistence before `sim_app.close()`.
- Do **not** claim fully graceful shutdown unless demonstrated live.
