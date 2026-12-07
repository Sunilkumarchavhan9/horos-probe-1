# P64.1.1 — Adversarial & Regression Test Report

**Test Suites:** `Research-002/tests/test_p64_1_1_temporal_provenance_hardening.py` + `test_p64_1_active_probe_simulator.py`  
**Fixture Policy:** Synthetic in-memory fixtures only. Zero simulator rollouts, zero dataset generation, zero model training, zero holdout access.

| Test Function | Verified Hardening |
|---|---|
| `test_temporal_decision_earlier_and_beyond_history_rejected` | Rejects `t_dec < last_obs_t` (future leak) and `t_dec > last_obs_t` (beyond history); accepts `t_dec == last_obs_t` |
| `test_duplicate_and_out_of_order_step_timestamps_rejected` | Rejects duplicate and decreasing `step_timestamp`s |
| `test_frozen_decision_record_rejects_post_decision_obs_and_actions` | Direct `FrozenDecisionRecord` rejects `max(observation_timestamps) > t_dec` |
| `test_provenance_hash_verification_and_tamper_detection` | Rejects bad provenance digest, post-construction field mutation, and mismatched `FrozenDecisionRecord` on `append()` |
| `test_challenge_outcome_consistency_enforced` | Rejects `outcome=1` with `t_slip=None`, `outcome=0` with `t_slip!=None`, `t_slip < challenge_start`, and `forecast_preceded_slip=False` |
| `test_quarantined_holdout_identifier_rejected` | Rejects `final_holdout_*` identifiers in `ActiveProbeEventRecord` |
