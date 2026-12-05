# P64.0 — Statistical Provenance Plan

**Sources:** P63.6, P63.8, P63.9, P63.9.1 audit reports; `statistical_bootstrap.py`; `evaluator.py`; `target_loader.py`  
**Status:** `PROPOSED` (Extension required for future Stage 4 dataset manifests)

---

## 1. Addressing P63.9's Independence Finding

P63.9 established that `source_cluster_id = f"seed:{seed}"` proves **seed distinctness** (necessary), **not** unconditional simulator/scenario independence (sufficient). If future experiments generate multiple trajectories from a shared scenario, shared object geometry, or shared initial-condition template across different integer seeds, resampling by `episode_id` alone will understate variance.

---

## 2. Required Future Dataset Manifest Fields

Every future dataset manifest (`accepted_manifest.json` / `stage4_experiment_manifest`) MUST record per-episode:

| Field | Purpose | Status |
|---|---|---|
| `scenario_id` | Identifies the physical scene / factorial cell `(mu_level, mass_level, profile)` | `PROPOSED` |
| `generator_cluster_id` | Identifies the highest-level independent generation unit (e.g. shared initial-state batch or policy rollout root) | `PROPOSED` |
| `canonical_episode_id` | Canonical ground-truth episode ID (`1:1` with HMAC `sample_id`) | `IMPLEMENTED` |
| `provenance_hash` | Unique per-episode provenance digest | `IMPLEMENTED` |
| `seed` | Unique simulator PRNG seed | `IMPLEMENTED` |
| `simulator_version` | Exact simulator/physics engine commit or version string | `PROPOSED` |
| `physics_config_sha256` | SHA-256 of contact/compliance/friction/timestep parameters | `PROPOSED` |
| `initial_condition_metadata` | Pose, initial normal preload, contact geometry, clearance | `PROPOSED` |

---

## 3. Cluster Accounting During Statistical Evaluation

- **Bootstrap Resampling Unit:** `source_cluster_id = generator_cluster_id` (when multiple episodes share a `generator_cluster_id`, aggregate their confusion matrices into one cluster record before `evaluate_episode_stratified_bootstrap` rather than treating them as independent).
- **Predeclared Strata:** `task:stratum:regime` (never label-dependent).
- **Reporting:** Disclose `n_timesteps` (noting overlapping-window multiplicity under `evaluate_hctt`), `n_episodes`, `n_unique_source_clusters`, `episodes_with_class`, `zero_support_classes_in_sample`, `point_estimate`, and `lcb95` (`5th` percentile, $B=10{,}000$).
