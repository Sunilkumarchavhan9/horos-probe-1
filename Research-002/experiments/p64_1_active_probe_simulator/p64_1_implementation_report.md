# P64.1 — Implementation Report

**Base Commit:** `1b45c302c9be2735abbb621412346bc47fd60c03` (`origin/main`, includes P64.0.1 / PR #77)  
**Branch:** `research/probe1-p641-active-probe-simulator`  
**Status:** Software foundation `IMPLEMENTED` & unit-tested; simulator rollouts & research execution remain `BLOCKED` (`PROPOSED_PENDING_HUMAN_APPROVAL`).

---

## 1. What Was Implemented vs. Reused

- **Implemented (`Research-002/src/world_model_vnext/active_probe_simulator.py`):**
  - Two-phase state machine (`ProbePhase`: `INITIALIZED -> PROBING -> DECISION_COMMITTED -> CHALLENGE_RECORDED`).
  - `SafeProbeSession` (`validate_probe_action`, `validate_force_limits`, `record_probe_step`, `commit_decision`).
  - `FrozenDecisionRecord` (frozen dataclass + read-only NumPy history buffers + `record_sha256` integrity digest).
  - `HeldOutChallengeRecorder` & `ChallengeOutcomeRecord` (strictly post-commitment challenge outcome recording).
  - `FrictionProfileSpec` (`constant`, `step`, `ramp`) & `PhysicalConditionConfig` (validating against verified `CompliantPreLiftContactEnv` friction/mass values).
  - `compute_first_observable_slip_timestamp` & `is_forecast_strictly_pre_slip` (`max(abs(next_states[:, 16:20])) >= 1.0e-4 m/s`).
  - `ActiveProbeEventRecord` & `ActiveProbeEventLog` (`horos_active_probe_dataset_v1.0` append-only provenance logging).
- **Reused (Unmodified):**
  - `CompliantPreLiftContactEnv` (`Research-002/src/environment/compliant_prelift_env.py`) — verified `23D` state, `5D` action, `dt=0.01 s`, friction `[0.12, 0.18, 0.22, 0.24, 0.40, 0.50, 0.60]`, mass `[0.350, 0.475, 0.550, 0.600, 0.700] kg`.
  - `ContractViolationError` & `is_compromised_holdout_sample_id` (`contracts.py`), `statistical_bootstrap.py`, `runner.py`.

---

## 2. Unverified Simulator Assumptions & Limitations

1. **Ramp Friction Profile (`UNVERIFIED_IN_ENV`):** `FrictionProfileSpec("ramp", ...)` validates configuration parameters, **but** `CompliantPreLiftContactEnv` currently implements `nominal` (constant), `A` (step friction), and `B` (mass ramp) only (`env_native_supported = False` for friction ramp).
2. **Physical Executability:** Pure unit tests verify software contracts on synthetic arrays only. They do **not** prove that `CompliantPreLiftContactEnv` can physically execute a `<= 10%`-contaminated probe across all factorial cells.
3. **Source-Cluster Independence:** `ActiveProbeEventLog` records `generator_cluster_id`; statistical resampling must group by `generator_cluster_id`, not assume distinct `seed`s prove physical independence.
