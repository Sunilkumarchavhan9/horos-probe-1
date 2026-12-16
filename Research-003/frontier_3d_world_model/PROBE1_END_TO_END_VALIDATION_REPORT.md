# HOROS PROBE-1 — Phase 0.4.10 End-to-End Validation Report

**Compute Used:** CPU-only (`$0.00` GPU credits consumed).  
**Fixtures Used:** Synthetic `Experiment01EpisodeBundle` -> `bundle_to_hdf5_payload()` -> `save_episode_hdf5()` fixtures (software contract verification only; never presented as real physical simulation performance).

---

## 1. End-to-End Verified Contracts (`test_phase0410_simulator_contract.py`)
1. **Producer-to-Adapter Compatibility:** Verified `bundle_to_hdf5_payload()` HDF5 files load cleanly via `load_hdf5_episode_for_probe1()` into canonical `(T, 37)` states and `(T, 7)` or `(T, 6)` actions.
2. **Subaction Selection:** Verified `subaction_mode="first" | "last" | "sum"` on `(T, 5, 6)` `control_subactions`.
3. **Timing & Physical Context Validation:** Verified `control_hz != 100` rejection and `PhysicalContextSpec` geometric constraint enforcement (`hole_radius_m > peg_radius_m`).
4. **Exact Resume Hash Enforcement:** Verified `exact_resume=True` rejects mismatched `config_sha256` and mismatched `dataset_sha256`, while `exact_resume=False` is explicitly recorded as `resume_mode="warm_start"`.
5. **Multi-Horizon Evaluation:** Verified `evaluate_probe1_prediction()` over `H=1, 3` on held-out synthetic test split.
