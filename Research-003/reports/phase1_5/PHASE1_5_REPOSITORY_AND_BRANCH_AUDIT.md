# HOROS PROBE-1 — Phase 1.5 Repository & Branch Audit

- **Repository:** `Sunilkumarchavhan9/horos-probe-1`
- **Active Branch:** `research/probe1-coupled-dynamics-telemetry`
- **Base HEAD:** `6238d8a1909d52e39bf6e3e622807694f5d098d6` (PR #173 merge + Phase 1.4/1.4.1 commit `7db1dd5`)
- **Existing HCTT-256 Implementation:** Present directly on this branch under `Research-002/src/world_model_vnext/` (`hctt.py`, `contracts.py`, `dataset.py`, `losses.py`, `losses_v2.py`, `runner.py`, `scoped_training_auth_v2.py`, etc.).
- **Local HCTT-256 Checkpoints:** **None** found locally (only `Research-002/checkpoints/phase3_4/`).
- **Local PyTorch:** **Not installed** in `.venv` (`torch=False`, `numpy=1.26.4`, `scipy=1.14.1`, `h5py=3.12.1`, `pytest=8.3.3`).
- **Protected Assets:** Accepted Smoke-25 controller (`e6fe623`), safety limits, frozen GRU baseline, and 9 original Smoke-22/24/26 files preserved untouched.
