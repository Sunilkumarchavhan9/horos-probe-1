# P64.1 — Interface & Provenance Contract

**Module:** `Research-002/src/world_model_vnext/active_probe_simulator.py`  
**Schema:** `horos_active_probe_dataset_v1.0`

| Symbol | Contract |
|---|---|
| `compute_first_observable_slip_timestamp(next_states, threshold_mps=1e-4)` | Validates `(T, 23)` finite array; returns smallest `t` with `max(abs(next_states[t, 16:20])) >= 1e-4` or `None`. |
| `is_forecast_strictly_pre_slip(decision_timestamp, first_observable_slip_timestamp)` | Returns `True` iff `t_slip is None` or `t_dec < t_slip`. |
| `FrictionProfileSpec` | Validates `constant`, `step`, `ramp` profiles; exposes `env_native_supported`. |
| `PhysicalConditionConfig` | Validates `(friction_profile, object_mass_kg, dt_s)` against verified `CompliantPreLiftContactEnv` values (`[0.12..0.60]`, `[0.350..0.700] kg`). |
| `SafeProbeSession` | Enforces phase transitions, `Fn <= 20 N`, `Ft <= 15 N`, contamination tracking, and `t_probe_start <= t_dec < t_challenge_start` + `t_dec < t_slip`. |
| `FrozenDecisionRecord` | Immutable prediction snapshot with `record_sha256` and `verify_integrity()`. |
| `HeldOutChallengeRecorder` | Accepts verified `FrozenDecisionRecord` and emits separate `ChallengeOutcomeRecord`. |
| `ActiveProbeEventRecord` / `ActiveProbeEventLog` | Append-only provenance log enforcing all 17 required fields, `split in ("train","val","calib","test")`, quarantine rejection, and uniqueness of `episode_id`, `canonical_episode_id`, and `provenance_hash`. |
