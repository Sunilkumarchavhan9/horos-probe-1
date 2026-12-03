# P63.9 — P63.8 Integration Review (`evaluate_hctt`)

**Sources:** `evaluator.py:541-720`, `evaluator.py:965-1035`, `contracts.py`

| Audit Question | Result | Evidence |
|---|---|---|
| Does each episode contribute exactly one episode record? | **YES** | `episode_mode_buffers` keys by `sample_id`; repeated sliding windows append to that episode's buffer and produce 1 `EpisodeClassificationRecord`. |
| Are all valid timesteps assigned to the correct episode? | **YES (with window-multiplicity caveat)** | `sample_ids_batch` length is checked against `t_modes.shape[0]` and `valid_flat[b_i]` assigns valid window steps to `sid`. Note: overlapping windows repeat interior timesteps in `n_timesteps`. |
| Is metadata joined using verified identity relationships? | **YES (after P63.9 hardening)** | `build_episode_records_from_target_loader` now verifies non-empty `canonical_episode_id`, `provenance_hash`, `task`, `stratum`, `regime`, integer `seed`, and 1:1 uniqueness across `sample_id`, `canonical_episode_id`, `provenance_hash`, and `seed`. |
| Are bootstrap strata predeclared? | **YES** | `f"{task}:{stratum}:{regime}"` from `AuditEpisodeTargets`, never derived from labels or predictions. |
| Is independence metadata honestly represented? | **PARTIAL / CONDITIONAL** | `source_cluster_id = f"seed:{seed}"` verifies seed uniqueness, which is a necessary condition, not unconditional proof of simulator independence across unknown future cohorts. |
| Are confidence bounds computed from the correct resampling unit? | **YES** | Resampling unit is `"episode"`. |
| Do redacted reports contain all required statistical fields? | **YES** | `verify_redacted_benchmark_output` enforces all 22 `REQUIRED_STATISTICAL_REPORT_KEYS` and blocks identifier leaks. |
| Are no threshold-pass claims emitted without authorized evidence? | **YES** | No threshold-pass claim is emitted; `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`. |
