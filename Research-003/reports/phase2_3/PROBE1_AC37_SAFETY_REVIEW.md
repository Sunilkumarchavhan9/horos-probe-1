# HOROS PROBE-1 — AC.37 Safety Review

**Date:** 2027-01-02

- `AC33R-D1` (no constructor defaults): **CLOSED**
- `AC33R-D2` (mandatory `500 Hz` substep telemetry): **CLOSED**
- `AC33R-D3` (in-controller orientation guard): **CLOSED**
- `AC33R-D4` (owner-thread Strategy B shutdown): **RESOLVED FOR TESTED AC.36 PATH** (`< 1.0 s` close, `returncode=0`, `0` containers)
- **Pre-shutdown capture ordering:** **REMEDIATED** (`phase23ac37_pre_shutdown_capture.py`)
- **Controls preserved:** `TRAINING_PERMITTED=0` | `PERSISTENCE_ENABLED=0` | `EXECUTION_AUTHORIZED=0`.
