# P64.1 — Static Qualification Report

**Test Suite:** `Research-002/tests/test_p64_1_active_probe_simulator.py`  
**Execution Policy:** Pure unit & synthetic tests only. Zero simulator `step()` calls, zero dataset generation, zero model training, zero holdout access.

> **Qualification Scope Notice:** Passing these unit tests establishes **software contract correctness only**. It does **not** qualify `CompliantPreLiftContactEnv` physically or establish any scientific hypothesis (`H1`–`H8`).

| Test Function | Verified Contract |
|---|---|
| `test_valid_probe_configurations_constant_step_and_ramp` | Valid `constant`, `step`, `ramp` configs, `env_native_supported` flags, and `physics_config_sha256` |
| `test_invalid_friction_and_mass_configurations_rejected` | Incompatible profile fields, unverified $\mu$/mass values, and negative $\mu$ rejected |
| `test_force_limits_and_invalid_phase_transitions` | Invalid phase orderings, `Fn > 20 N`, and `Ft > 15 N` raise `ContractViolationError` |
| `test_first_observable_slip_and_pre_slip_forecast_invariant` | Exact `1e-4 m/s` threshold on `next_states[:, 16:20]` and `t_dec < t_slip` check |
| `test_contamination_and_rejection_of_post_slip_decision` | Tracks `probe_contaminated` and rejects `t_dec >= t_slip` as detection |
| `test_decision_immutability_timestamp_ordering_and_challenge_isolation` | Enforces `t_probe_start <= t_dec < t_challenge_start`, frozen dataclass/buffers, `verify_integrity()`, and `HeldOutChallengeRecorder` separation |
| `test_append_only_event_log_provenance_and_contamination_rate` | Rejects duplicate IDs/hashes, invalid splits (`final_holdout`), and blank provenance; verifies `contamination_rate()` |
| `test_governance_and_registered_hypotheses_preserved` | Confirms `TRAINING_PERMITTED == 0`, `EXECUTION_AUTHORIZED == 0`, and `H1`–`H8` thresholds unchanged |
