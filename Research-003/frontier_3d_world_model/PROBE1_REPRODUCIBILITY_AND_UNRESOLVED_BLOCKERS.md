# HOROS PROBE-1 — Reproducibility & Unresolved Blockers

**Date:** 2026-12-15  
**Branch:** `research/probe1-phase0-4-9-data-integrity`

---

## 1. Reproducibility Guarantees
- Deterministic seeded initialization (`Probe1ModelConfig.seed`), exact resume RNG restoration (`torch` + `numpy`), configuration-independent splits (`audit_dataset_splits`), SHA-256 checkpoint & dataset provenance (`dataset_sha256`, `config_sha256`, `best_checkpoint_sha256`, `last_checkpoint_sha256`), and fail-closed CLI validation (`validate_probe1_dataset.py`).

## 2. Explicit Unresolved Blockers
1. **No real physical simulation dataset yet:** Operations A (`phase03g-brev-qual-01`), B (`phase043_smoke_collection`), and C (`phase043_pilot_collection`) have not yet been executed on a native Linux R580 GPU host (e.g., NVIDIA Brev).
2. **`wrench_6d` and `tactile_forces`:** Still `NOT_IMPLEMENTED` in `Experiment01StepRecord`.
3. **Recovery-labelled trajectories:** Not yet collected; recovery policy training remains deferred.
4. **Real-data benchmark evaluation:** PROBE-1 has **not** yet been trained or evaluated on real physical trajectories.
