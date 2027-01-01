# PROBE-1 — Baseline Data Readiness

**HEAD:** `4532c122dcd4a2d0227c2ad4be09c948efe4c31f`  
**Mode:** Strictly offline CPU inspection (no Modal, no GPU, no Isaac Sim).

## Inventory by Data Class
| Artifact | Location | Tracked | Data Class | Steps / Frames | Required 7-DoF Vectors | Key Integrity Finding |
|---|---|---|---|---|---|---|
| `p16_nominal_approach_00.json` | `Research-003/experiments/phase23u_verified_ep00/` | No (local untracked) | Raw simulator time-series (`probe1_p23p_single_episode_v1.0`) | `400` (`dt=0.010000 s`) | `q_rad`, `dq_rad_s`, `q_target_rad` (`7-D`), `applied/computed_torque_nm`, `contact_force_n` (`15` nonzero, max `12.4942 N`), `wrench_6d=None` | **FK MISMATCH:** `fk_vs_sim_mean=0.3454 m`, `fk_vs_sim_max=0.5227 m` |
| `p16_nominal_approach_01.json` | `Research-003/experiments/phase23z_verified_ep01/` | No (local untracked) | Raw simulator time-series (`probe1_p23p_single_episode_v1.0`) | `400` (`dt=0.010000 s`) | Same fields; `contact_force_n` (`79` nonzero, max **`496.8504 N`**), `wrench_6d=None` | **FK EXACT MATCH:** `fk_vs_sim_mean=0.0000 m`, `fk_vs_sim_max=0.0000 m` |
| `phase043-modal-smoke-{22,24,26}` (`ep_pilot_0000_telemetry.json` + `.h5`) | `Research-003/experiments/phase043_modal_smoke_{22,24,26}_artifacts/` | No (local untracked) | Raw simulator time-series | `400` each (`dt=0.010000 s`) | `q_current`, `q_target` (`7-D`); `dq_rad_s` estimated via FD at 100 Hz; `contact_force_n=UNAVAILABLE_AT_100HZ`; `wrench_6d=UNAVAILABLE` | All 3 pass `qualify_episode()` |
| `phase23v_ep00_trajectory_metrics.csv` / `phase23z_ep01_trajectory_metrics.csv` | `Research-003/reports/phase2_3/` | Yes | Per-step derived metrics (norms/errors) | `400` rows (+ header) each | **Missing** raw 7-DoF `q_rad`, `dq_rad_s`, `q_target_rad` | Cannot be used directly as baseline inputs |
| `benchmark_horos_001/outputs/per_episode_metrics.csv` | `Research-003/benchmark_horos_001/outputs/` | Yes | Aggregated episode metrics | Summary rows | None | Not raw observations |
| `Research-002/datasets/` + `stage3_production/` | `Research-002/` | Yes | Synthetic `15-D` state / `6-D` action physics | `700` audited + `1,000` stage-3 `.npz` | Incompatible schema (`15-D`/`6-D`, not Franka `7-DoF`) | Not reusable drop-in for Franka 7-DoF baselines |

## SHA-256 Digests Verified Locally
- `p16_nominal_approach_00.json`: `51effc2734ec93eb...`
- `p16_nominal_approach_01.json`: `8ac24f9f90a71f1b...`

## Verdict
Sufficient **local untracked** raw simulator trajectories exist (`5` episodes × `400` steps = `2,000` control steps) to run reproducible **CPU analytical baseline evaluations**, but **zero** tracked raw 7-DoF episodes exist in git, and **zero** multi-seed V2.1 episodes exist for training/generalization claims.
