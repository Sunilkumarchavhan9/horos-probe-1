# P63.8 — Redacted Benchmark Report Schema

**Contract:** `Research-002/src/world_model_vnext/contracts.py` (`REQUIRED_STATISTICAL_REPORT_KEYS`, `verify_redacted_benchmark_output`)

---

## 1. `contact_mode_bootstrap` Sub-Dictionary Schema (22 Required Keys)

| Key | Type | Meaning |
|---|---|---|
| `point_estimate` | `float` | Pooled `macro_f1_all_5` on unresampled aggregate $5 \times 5$ confusion matrix |
| `lcb95` | `float` | One-sided 95% lower confidence bound (`5th` percentile of episode-cluster replicates) |
| `ci95_lower` | `float` | `2.5th` percentile of bootstrap distribution |
| `ci95_upper` | `float` | `97.5th` percentile of bootstrap distribution |
| `bootstrap_mean` | `float` | Mean of bootstrap replicates |
| `bootstrap_median` | `float` | Median of bootstrap replicates |
| `bootstrap_std` | `float` | Sample standard deviation (`ddof=1`) of bootstrap replicates |
| `n_episodes` | `int` | Total distinct episodes evaluated |
| `n_timesteps` | `int` | Total valid future timesteps evaluated |
| `n_strata` | `int` | Number of predeclared metadata strata |
| `strata_episode_counts` | `Dict[str, int]` | Episode count per predeclared stratum |
| `n_unique_source_clusters` | `int \| None` | Distinct verified `source_cluster_id` (`seed`) count |
| `independence_metadata_verified` | `bool` | Whether unique `source_cluster_id` was verified for all episodes |
| `episodes_with_class` | `Dict[int, int]` | Number of episodes containing $\ge 1$ true timestep of each mode `0..4` |
| `zero_support_classes_in_sample` | `List[int]` | Operational modes in `0..4` with `0` true timesteps |
| `absent_class_disclosure` | `str` | Explicit disclosure of any zero-support modes |
| `per_class` | `Dict[str, Dict]` | Per-mode `mode_id`, `support` (timesteps), `episodes_with_class`, `precision`, `recall`, `f1` |
| `confusion_matrix` | `List[List[int]]` | Aggregate $5 \times 5$ confusion matrix ordered `0..4` |
| `n_bootstrap` | `int` | Replicate count (default `10_000`) |
| `seed` | `int` | Deterministic bootstrap PRNG seed (`>= 0`) |
| `quantile_method` | `str` | Percentile interpolation method (`"linear"`) |
| `resampling_unit` | `str` | Must equal `"episode"` |

---

## 2. Redaction & Anti-Inflation Rules

- `verify_redacted_benchmark_output` blocks any `sample_id`, `episode_ids`, `per_episode`, `seeds`, `episode_seeds`, `step_mu_true`, `step_mass_kg`, or `raw_trajectories` keys.
- Timestep support (`per_class[mode].support`), episode support (`episodes_with_class[mode]`), and source-cluster support (`n_unique_source_clusters`) are strictly separated.
- No threshold-pass claim is emitted; `point_estimate` is never substituted for `lcb95`.
