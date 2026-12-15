# HOROS PROBE-1 — Training Readiness Report

**Preflight Script:** `Research-003/scripts/probe1_training_preflight.py`  
**Status:** **`BLOCKED` for real physical trajectory training** (awaiting Brev Operation A, B, and C real HDF5 dataset generation).

---

## 1. Readiness Checklist
- **Code & Unit Infrastructure:** **READY** (canonical 37D adapter, masked losses, AdamW/Cosine training loop, SHA-256 checkpointing, and multi-horizon evaluation implemented and verified on CPU).
- **Real Simulation Dataset:** **`BLOCKED`** (Operations A, B, and C have not yet generated verified HDF5 trajectories).
- **Training Preflight Behavior:** `evaluate_training_readiness()` fails closed (`status: "BLOCKED"`, exit code `1`) whenever the dataset directory is missing, empty, schema-invalid, or has split leakage.
