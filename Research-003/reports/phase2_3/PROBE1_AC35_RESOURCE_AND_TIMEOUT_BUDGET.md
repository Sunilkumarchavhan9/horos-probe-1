# HOROS PROBE-1 — AC.35 Resource and Timeout Budget

**Date:** 2027-01-02  
**Target:** `phase23ac35-isaac510-lifecycle-01` (lifecycle-only, `0` contact steps)

| Parameter | Budget | Basis |
|---|---|---|
| GPU | `1 × NVIDIA L40S` | `45508 MiB` VRAM, verified in AC.27 / AC.31 |
| Rate (est.) | `$2.30 / hr` | Historical AC.27/AC.31 baseline |
| Startup timeout | `180 s` | Headless container + Kit launch |
| Execution timeout | `300 s` | Lifecycle-only (no trajectory) |
| Shutdown timeout | `15.0 s` | Unchanged (no blind bump) |
| Retries | `0` | Fail-closed single attempt |
| Estimated cost | `< $0.03 USD` | ~45 s total runtime |
| Client-side spend guard | `$0.25 USD` | **Not** a hard server-side billing cap |
