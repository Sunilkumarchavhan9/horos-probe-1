# P64.1.1 — Canonical Provenance Hash & Challenge Consistency Contract

**Canonical Hash Function:** `compute_active_probe_provenance_hash(...)` (`active_probe_simulator.py`)

**Participating Fields (16 fields, serialized via `json.dumps(payload, sort_keys=True, separators=(",", ":"))` and hashed with SHA-256):**
`schema_version`, `episode_id`, `canonical_episode_id`, `scenario_id`, `generator_cluster_id`, `seed`, `simulator_version`, `physics_config_sha256`, `probe_start_timestamp`, `decision_timestamp`, `challenge_start_timestamp`, `first_observable_slip_timestamp`, `probe_contaminated`, `challenge_outcome`, `split`, `decision_record_sha256`.

**Verification & Consistency Rules:**
1. `ActiveProbeEventRecord.__post_init__` recomputes `compute_provenance_hash()` and raises `ContractViolationError` on any mismatch.
2. `ActiveProbeEventLog.append(event, decision_record=None)` calls `event.verify_integrity(decision_record)` (verifying event hash, `FrozenDecisionRecord.verify_integrity()`, matching `episode_id`, and matching `decision_record_sha256`) and preserves append-only uniqueness (`episode_id`, `canonical_episode_id`, `provenance_hash`).
3. `ChallengeOutcomeRecord`, `HeldOutChallengeRecorder`, and `ActiveProbeEventRecord` enforce mutual consistency between `challenge_outcome`, `challenge_start_timestamp`, `decision_timestamp`, `first_observable_slip_timestamp`, and `forecast_preceded_slip`.
