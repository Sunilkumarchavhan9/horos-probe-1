# HOROS 0.0.1 Benchmark Package (`PROBE-1` Franka Peg-in-Hole)

Reproducible evaluation package built on top of `Research-003/src/probe1_3d/probe1_evaluation.py` and `probe1_data_adapter.py`.

## Guarantees & Honesty Policy
- **Frozen baseline verification:** Automatically asserts `Probe1ModelConfig().config_sha256 == "b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468"`.
- **No fabricated scores:** When no trained GRU checkpoint exists, the runner explicitly records `NOT_TRAINED_YET` and evaluates only the deterministic `persistence` baseline on real causal windows.
- **No unverified competitor claims:** Published external competitor results are never mixed with measured HOROS results, and no superiority claims are made without access to competitor models and a common evaluation harness.

## Setup & Reproducible Execution

```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/benchmark_horos_001/run_benchmark.py `
  --artifact-dir Research-003/experiments/phase043_modal_smoke_20_artifacts `
  --artifact-dir Research-003/experiments/phase043_modal_smoke_22_artifacts `
  --artifact-dir Research-003/experiments/phase043_modal_smoke_24_artifacts `
  --artifact-dir Research-003/experiments/phase043_modal_smoke_26_artifacts `
  --output-dir Research-003/benchmark_horos_001/outputs
```

Pass `--checkpoint <path>` once a validated multi-config dataset has trained the frozen GRU baseline.

## Outputs
- `benchmark_results.json` — machine-readable per-episode, aggregate, failure-category, and causal-window metrics.
- `per_episode_metrics.csv` — flat CSV table for spreadsheet/statistical analysis.
- `BENCHMARK_REPORT.md` — human-readable summary report.

## Failure Categories
- `none` — verified insertion success.
- `alignment_or_horizon_exhausted` — episode hit step horizon without verified insertion (`horizon_reached_no_insertion`).
- `high_contact_jam` — contact force exceeded safety limit (`high_contact_jam` or `> 20 N`).
- `interrupted` — execution interrupted before completion.
