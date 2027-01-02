# HOROS PROBE-1 — AC.33 Contact Detection Latency Review

**Date:** 2027-01-01  
**Status:** **`READY_FOR_OWNER_REVIEW`**

## 1. Verified Latency Findings
| Interface | Rate | Measured / Documented Latency Behavior |
|---|---:|---|
| Legacy `v1.0` (`ep01`) | `100 Hz` | **1-control-frame (`10 ms`) lag:** `vz` arrested on frames `211`, `238`, `385` while nonzero force appeared on frames `212`, `239`, `386`. |
| AC.31 `v1.1` (`substep_contact_forces`) | `500 Hz` (`0.002 s`) | All 5 substeps captured per control tick with 4 wall filters (`AVAILABLE`, `0` missing). Response latency **under real load** remains unverified until live contact occurs. |
| AC.32S controller interface | `100 Hz` (`0.010 s`) | Checks **both** control-step force norm and peak across all `5` `500 Hz` substep norms; aborts immediately on missing/invalid readings (never treats missing as `0.0 N`). |

## 2. Mitigation for Delayed Telemetry
- Slow, bounded physical approach speed (`descent_velocity_m_s`, pending owner approval) limits maximum travel during a single `10 ms` control interval.
- Passing all `5` `500 Hz` substep force norms into AC.32S guarantees peak intra-step spikes trigger `ABORT` on the immediately following tick rather than being lost to `100 Hz` decimation.
- `test_excessive_force_and_delayed_force_telemetry` verifies harness behavior under explicit 1-step force delay (`force_delay_steps=1`).
