# HOROS PROBE-1 — AC.36 Shutdown Verification (Live Executed)

**Date:** 2027-01-02  
**Modal App ID:** `ap-StDVCEMnLollcUBYsrCE35`  
**Shutdown Configuration:** `shutdown_on_owner_thread=True`, `call_sim_ctx_stop=False` (Strategy B), `15.0 s` hard alarm

## Live Comparison: AC.27 / AC.31 vs AC.36
| Metric | AC.27 / AC.31 (Daemon Worker Thread) | AC.36 (Owner Thread) |
|---|---|---|
| Total wall duration | ~53–55 s (incl. trajectory) | **`11.221 s`** (startup ~10.2 s + close **< 1.0 s**) |
| `sim_app.close()` timeout (`15.0 s`) | **TIMED OUT (`15.007 s`)** | **DID NOT TIME OUT (< 1.0 s!)** |
| Subprocess `returncode` | `1` (`SHUTDOWN_INCOMPLETE`) | **`0` (CLEAN EXIT)** |
| Active Modal containers after exit | `0` | **`0`** |

## Critical Scientific Caveat (`report: null`)
- `report` in the wrapper JSON was `null` because **`sim_app.close()` on the owner/main thread exited the process directly with code `0` (`os._exit(0)`-style behavior in Omniverse Kit)** before the post-close `print("AC36_JSON:" + ...)` line executed.
- **Implication for `AC33R-D4`:** This is **strong live evidence** that calling `sim_app.close()` on the **owner/main thread** eliminates the `15.007 s` daemon-thread hang and exits cleanly in `< 1.0 s` with `returncode = 0`!
- **Engineering implication for future contact diagnostics:** Any artifact serialization / telemetry dump / SHA-256 verification **MUST** run **before** calling `sim_app.close()` on the main thread (never after!).
