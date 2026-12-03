# P63.9 — Independence & Provenance Audit

**Sources:** `evaluator.py`, `statistical_bootstrap.py`, `target_loader.py`, `splits.py`

---

## 1. Does `source_cluster_id = f"seed:{seed}"` Establish Statistical Independence?

**Finding:** **NO — `seed` uniqueness is a necessary condition, not a sufficient proof of statistical independence.**

### Audit Evidence
1. **What `f"seed:{seed}"` establishes:** It proves that no two evaluated episodes share the exact same integer `seed` field in `AuditEpisodeTargets`.
2. **What it does NOT establish:**
   - **Shared scenario / initial-condition generators:** Different seeds (`1000`, `1001`) could still be drawn from a shared parameter sweep, shared object geometry, or deterministic trajectory perturbation template.
   - **Common simulator / generator provenance:** `AuditEpisodeTargets` does not carry a `scenario_id` or `generator_cluster_id`.
   - **Cross-split / sealed holdout provenance:** `final_holdout/` and `final_test` remain uninspected (`FINAL_HOLDOUT_EVALUATION = BLOCKED`).
3. **Honest Reporting Requirement:** `independence_metadata_verified: true` in `contact_mode_bootstrap` must be interpreted strictly as **"unique `source_cluster_id` (`seed`) + unique `canonical_episode_id` + unique `provenance_hash` verified"**, NOT as unconditional proof of physical/simulator independence across unknown future cohorts.
