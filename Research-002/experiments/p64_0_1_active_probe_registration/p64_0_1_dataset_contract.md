# P64.0.1 — Canonical Dataset & Provenance Contract

**Status:** `PROPOSED_PENDING_HUMAN_APPROVAL` (No dataset generation or seed allocation authorized)  
**References:** `target_loader.py` (`AuditEpisodeTargets`), `splits.py`, P63.9 & P64.0 provenance plans.

---

## 1. Proposed Episode Schema (`horos_active_probe_dataset_v1.0`)

Each episode record MUST contain:
- **Identity & Clustering:** `episode_id` (opaque join key), `canonical_episode_id` (1:1 ground-truth ID), `scenario_id` (factorial cell / scene), `generator_cluster_id` (independent generation root), `seed`.
- **Environment & Physics Provenance:** `simulator_version`, `physics_config_sha256`, `initial_condition_metadata`, `friction_profile`, `object_mass`, `task_id` (`"compliant_prelift"`), `provenance_hash`.
- **Sequences (`100 Hz`):** `state_sequence` `(T, 23)`, `action_sequence` `(T, 5)`, `wrench_sequence` `(T, 6)`, `contact_sequence`.
- **Two-Phase Timestamps & Outcomes:** `probe_start` (`t_probe`), `decision_timestamp` (`t_dec`), `challenge_start`, `first_observable_slip_timestamp` (`t_slip` or `null`), `probe_contaminated` (`bool`), `challenge_outcome` (`Y in {0, 1}`), `split` (`train | val | calib | test`).

---

## 2. Factorial Design & Split Separation Rules

- **Factorial Grid:** $\ge 4$ friction levels $\times \ge 4$ mass levels (from verified simulator values), crossed with `{constant, step, ramp}` friction profiles.
- **Independence Rule:** Unique `seed` is necessary but **not** sufficient for independence; statistical resampling MUST group by `generator_cluster_id` (and verify 1:1 `episode_id <-> canonical_episode_id <-> provenance_hash`).
- **Split Separation:** Disjoint `train / val / calib / test` by both `seed` and `scenario_id` / `generator_cluster_id`, with held-out `(mu, mass)` levels reserved for `test`. `final_holdout/` remains sealed and untouched.
