# P63.9 — Episode Identity Audit (`sample_id` vs. `canonical_episode_id`)

**Sources:** `target_loader.py` (`AuditTargetLoader`, `AuditEpisodeTargets`), `dataset.py`, `evaluator.py`

---

## 1. Identity Roles in HOROS PROBE-1

| Identifier | Scope | Role | Verified Properties |
|---|---|---|---|
| **`sample_id`** | Model-visible NPZ & `HCTTTemporalDataset` | Opaque HMAC-SHA256 pseudonym (`HMAC(audit_salt, canonical_episode_id)`) | Prevents `canonical_episode_id` leakage into model inputs; unique in `AuditTargetLoader` |
| **`canonical_episode_id`** | Privileged `AuditTargetLoader` & manifests | Canonical ground-truth episode identifier | Unique in `AuditTargetLoader` (`target_loader.py:162`); 1:1 with `sample_id` when HMAC-verified |
| **`seed`** | Privileged `AuditEpisodeTargets` | Simulator PRNG seed (`int`) | Unique in `AuditTargetLoader` (`target_loader.py:162`) |
| **`provenance_hash`** | Privileged `AuditEpisodeTargets` | Episode provenance digest | Matches `accepted_manifest.json` and `.privileged.json` (`target_loader.py:196`) |

---

## 2. Which Identifier Should Be the Canonical Bootstrap Episode Identity?

- **In `evaluate_hctt`:** `HCTTTemporalDataset` exposes `sample_id` per window (`dataset.py:332`), while `AuditTargetLoader` maps `sample_id -> AuditEpisodeTargets(canonical_episode_id, seed, provenance_hash, task, stratum, regime)`.
- **Audit Determination:**
  - `sample_id` is valid as the join key and `EpisodeClassificationRecord.episode_id` **if and only if** 1:1 bijection with `canonical_episode_id`, `seed`, and `provenance_hash` is enforced before bootstrap construction.
  - Because `build_episode_records_from_target_loader` previously did not enforce `canonical_episode_id` or `provenance_hash` uniqueness, two distinct `sample_id`s could alias one `canonical_episode_id` or `provenance_hash` in custom/multi-root loaders.
  - **Correction Applied:** `build_episode_records_from_target_loader` now rejects duplicate `canonical_episode_id`s and duplicate `provenance_hash`es with `ContractViolationError`.
