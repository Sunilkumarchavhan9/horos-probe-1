# HOROS 0.0.1 Technical Demo (`PROBE-1` Franka Peg-in-Hole)

Minimal, reproducible demo replaying **actual recorded Isaac Sim execution artifacts** (`phase043-modal-smoke-26`) with zero fabricated footage, metrics, or success claims.

## Setup & Run

```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/demo_horos_001/run_demo.py `
  --artifact-dir Research-003/experiments/phase043_modal_smoke_26_artifacts `
  --output-dir Research-003/demo_horos_001/outputs
```

## Generated Outputs
- `outputs/demo_summary.json` — initial state, controller I/O, trajectory summary, safety/contact telemetry, honest final outcome, and frozen GRU baseline verification.
- `outputs/smoke26_peg_tip_error.svg` — vector plot of radial, X, and Y peg-tip error across all 400 control steps, with amber bands marking gated `q_ref` decay activations.

See [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for the 2-minute technical walkthrough.
