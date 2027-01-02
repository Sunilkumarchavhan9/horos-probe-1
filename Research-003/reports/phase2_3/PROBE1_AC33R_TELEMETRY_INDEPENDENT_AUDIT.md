# HOROS PROBE-1 — AC.33R Independent Telemetry Audit

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_DECISIONS`**

All key metrics were **independently recomputed** directly from the unmodified original JSON files using Python:

| Artifact | Metric | Independent Recomputed Value | Matches Prior Report |
|---|---|---|---:|
| `ac31_contact_diagnostic_payload.json` | Canonical SHA-256 | `fa2500934dcb852013d8cf428cf57ff2b72f0af544589dc9a51069d00df2a120` | YES |
| `ac31_contact_diagnostic_payload.json` | Frames / Substeps | `260` / `1,300` (`500 Hz`, 4 wall filters) | YES |
| `p16_nominal_approach_01.json` (`ep01`) | Frames | `400` (`100 Hz`, no substep array) | YES |
| `p16_nominal_approach_01.json` (`ep01`) | Nonzero / `>= 0.5 N` | `79` / `69` | YES |
| `p16_nominal_approach_01.json` (`ep01`) | Peak Force | `496.850404 N` (`step 212`, `+Z`) | YES |
| `p16_nominal_approach_01.json` (`ep01`) | Force-Time Integral | `7.62284 N·s` | YES |

## Remaining Telemetry Limitation
- Live `force_matrix_w` response **under actual physical load** remains unmeasured (AC.31 recorded `0 / 1,300` nonzero samples due to V2.1 hover altitude `0.075 m`).
- Legacy `ep01` (`v1.0`) exhibits a **1-control-frame (`10 ms`) lag** between `vz` arrest and reported nonzero force; `v1.1` `500 Hz` substep capture is implemented and verified under free air only.
