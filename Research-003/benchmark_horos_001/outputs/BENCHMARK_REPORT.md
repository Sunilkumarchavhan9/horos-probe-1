# HOROS 0.0.1 Benchmark Report — PROBE-1 Franka Peg-in-Hole

> **Scope & Integrity Notice:** All numbers below are directly measured from real recorded Isaac Sim artifacts.
> No external closed-source competitor scores are fabricated or claimed superior without access to their models and a common evaluation.

## Frozen Baseline Identification

- **Architecture:** `gru`
- **Config SHA-256:** `b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468` (verified: `True`)
- **History / Horizon:** `10` / `10`
- **Hidden dim / Layers / Seed:** `128` / `2` / `3402026`
- **Trained GRU Checkpoint Status:** `NOT_TRAINED_YET`

## Per-Episode Results

| Job | Source | Steps | Init XY (mm) | Min XY (mm) | Final XY (mm) | Peak XY (mm) | Max Vel (m/s) | Max F (N) | Far-Field Decay | Acc Clips | Outcome | Failure Category |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `phase043-modal-smoke-20` | `hdf5_20hz_obj_center_fallback` | 250 | 159.14 | 6.73 | 7.71 | 159.14 | 0.1974 | 0.00 | -1 | -1 | `FAILED` | `alignment_or_horizon_exhausted` |
| `phase043-modal-smoke-22` | `telemetry_100hz_measured` | 400 | 161.16 | 0.56 | 65.07 | 162.06 | 0.2176 | 0.00 | 0 | 1 | `FAILED` | `alignment_or_horizon_exhausted` |
| `phase043-modal-smoke-24` | `telemetry_100hz_measured` | 400 | 161.16 | 31.34 | 31.34 | 176.03 | 0.1665 | 0.00 | 215 | 41 | `FAILED` | `alignment_or_horizon_exhausted` |
| `phase043-modal-smoke-26` | `telemetry_100hz_measured` | 400 | 161.16 | 9.53 | 9.93 | 162.06 | 0.1869 | 0.00 | 0 | 0 | `FAILED` | `alignment_or_horizon_exhausted` |

## Aggregate Summary

- **Episodes evaluated:** `4`
- **Verified insertion successes:** `0/4` (`0.00%`)
- **Min XY error (mm):** mean `12.0382`, std `11.6047`, min `0.559`, max `31.336`
- **Final XY error (mm):** mean `28.513`, std `23.0363`, min `7.7122`, max `65.074`
- **Failure categories:** `{"alignment_or_horizon_exhausted": 4}`

## World-Model Causal-Window Evaluation

- **Causal windows (`history_len=10`, `horizon=10`):** `214`
- **Frozen GRU checkpoint:** `NOT_TRAINED_YET` (no GRU predictions fabricated)
- **Persistence baseline horizon MSE:** `{}`
