# P63.9 — Independent Statistical Evaluator & Provenance Audit Report

**Base Commit:** `6aef6cdb322a22ea1fac21746385f6a8169ee292` (`origin/main`, includes P63.8)  
**Branch:** `research/probe1-p639-statistical-provenance-audit`  
**Governance:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED` | `D-01..D-07 = PENDING_HUMAN_SIGN_OFF`

---

## Executive Summary

An independent audit of `statistical_bootstrap.py`, `evaluator.py`, `target_loader.py`, `dataset.py`, and `contracts.py` confirmed that P63.8's episode-level bootstrap integration preserves episode-level resampling, fixed 5-class `macro_f1_all_5`, predeclared metadata stratification, and redacted report validation. However, the audit identified **three key provenance/semantic caveats**:

1. **Identity & Provenance Aliasing Gap (Hardened in P63.9):** `build_episode_records_from_target_loader` previously validated `sample_id` and `seed` uniqueness, **but** did not check `canonical_episode_id` or `provenance_hash` uniqueness. Hardened in `evaluator.py` to reject duplicate `canonical_episode_id`s and shared `provenance_hash`es.
2. **Independence Claim (`seed` != Proof of Independence):** Assigning `source_cluster_id = f"seed:{seed}"` establishes seed distinctness, **not** full simulator/generator independence (shared generation pipelines or correlated initial conditions remain unverified without explicit `scenario_id` / `generator_cluster_id` metadata).
3. **Overlapping Sliding-Window Multiplicity:** In `evaluate_hctt`, `episode_mode_buffers` aggregates predictions across overlapping sliding windows (`n_timesteps` = window-timestep evaluations, not unique raw episode steps). Bootstrap resampling still operates at the episode level, but this distinction must be documented in reports.
