# P63.9 — Required & Recommended Corrections

1. **Applied in P63.9 (`evaluator.py:build_episode_records_from_target_loader`):**
   - **Correction:** Enforce non-empty and globally unique `canonical_episode_id` and `provenance_hash` across all episodes in `episode_mode_buffers`.
   - **Justification:** Prevents two distinct `sample_id`s or `seed`s from aliasing the same underlying episode or source provenance without changing the statistical estimator.
2. **Future Stage 4 Enhancement (Deferred — Requires `AuditEpisodeTargets` / Manifest Extension):**
   - **Recommendation:** Add an explicit `scenario_id` / `generator_cluster_id` field to dataset audit manifests if future cohorts generate multiple episodes from shared initial conditions or common scenarios, so `source_cluster_id` can group at the true independent source level rather than assuming `seed` alone implies full independence.
3. **Reporting Clarity (No Code Change Needed):**
   - **Recommendation:** In Stage 4 benchmark reports, explicitly note that `contact_mode_bootstrap.n_timesteps` reflects window-timestep evaluations under sliding-window evaluation (`evaluate_hctt`), whereas `n_episodes` and `n_unique_source_clusters` count distinct episodes/seeds.
