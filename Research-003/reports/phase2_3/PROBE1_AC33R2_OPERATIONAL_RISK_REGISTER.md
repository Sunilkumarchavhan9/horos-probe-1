# HOROS PROBE-1 — AC.33R2 Operational Risk Register

**Date:** 2027-01-02

| ID | Risk | Severity | Offline Status | Residual Action |
|---|---|---|---|---|
| `AC33R-D4` | Live Isaac Sim 5.1.0 `sim_app.close()` hangs at `15.007 s` (`SHUTDOWN_INCOMPLETE`, `returncode=1`) | High | **OPEN** (mocked tests pass; live hang unverified) | Test `shutdown_on_owner_thread=True` in controlled AC.34 live diagnostic |
| `AC33R2-R1` | Non-owner teardown deadlock in Omniverse/Carb/CUDA/Vulkan | High | Diagnostic telemetry + opt-in owner-thread mode implemented | Verify empirically on Modal L40S under AC.34 authorization |
| `AC33R2-R2` | False-positive `shutdown_ok=True` on repeated/concurrent calls after timeout | Medium | **MITIGATED** (sticky `_shutdown_result` + `_lifecycle_lock`) | Maintain regression tests |
| `AC33R2-R3` | `sim_app.close()` runs with `sim_ctx.stop()` skipped (Strategy B) | Medium | Documented; `call_sim_ctx_stop=True` supported & ordered | Compare Strategy B vs `call_sim_ctx_stop=True` on live AC.34 run if authorized |
| `AC33R2-R4` | 14 AC.32S engineering parameters remain unapproved (`null`) | High | Preserved fail-closed (AC.33R1 D1 intact) | Owner approval required before AC.34 execution |
