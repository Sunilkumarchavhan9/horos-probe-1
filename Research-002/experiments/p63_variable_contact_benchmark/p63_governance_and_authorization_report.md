# HOROS PROBE-1 — P63.0 Governance & Authorization Report

## Mandatory Governance Invariants

| Invariant | Required State | Verified State |
|---|---|---|
| `TRAINING_PERMITTED` | `0` | `0` (`Research-002/src/world_model_vnext/runner.py`) |
| `EXECUTION_AUTHORIZED` | `0` | `0` (`Research-002/src/world_model_vnext/runner.py`) |
| `NEW_HOLDOUT_GENERATION` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` |
| `FINAL_HOLDOUT_EVALUATION` | `BLOCKED` | `BLOCKED` |
| Frozen Baseline `hctt.py` | Unmodified | Unmodified (`git diff -- Research-002/src/world_model_vnext/hctt.py` empty) |
| Stage 3.5 Holdout (`final_holdout`) | Quarantined / Unaccessed | Quarantined / Unaccessed |
| Model Training / Weight Updates | Zero | Zero |
| Locked Benchmark Thresholds | Unaltered | Unaltered (open tensions flagged in decision matrix) |
