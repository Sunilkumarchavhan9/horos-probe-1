# P64.0 — Staged Baseline & Implementation Roadmap

**Status:** `PROPOSED` (Zero execution authorized; `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`)

---

## 1. Mandatory Baseline Progression (Before Any HCTT Transformer)

No 6-layer transformer (`HCTT`) is justified until simpler baselines establish a falsifiable performance gap on the two-phase `(probe -> challenge)` protocol:

| Stage | Baseline / Model | Required Pass / Gate Before Advancing |
|---|---|---|
| **Stage 1** | **Static Physical Heuristic** (e.g., `Fz / g` mass reference, static preload/shear ratios) | Establishes non-learned physical baseline; confirms `P0` passive silent-change AUROC `<= 0.60` |
| **Stage 2** | **Analytical RLS / Kalman Compliance Estimator** | Tests classical online linear system-ID on `(states, wrenches, actions)` up to `t_dec < t_slip`; measures separate `mu` & `mass` $R^2$ |
| **Stage 3** | **Supervised Linear Baseline (`L`)** (logistic/ridge on last $L \in \{1,5,10\}$ frames at `t_dec`) | Must be beaten by `P1` active probe; sets the minimum learned linear bar |
| **Stage 4** | **Supervised MLP** (`B1`–`B3` style single-step / windowed MLP) | Tests whether nonlinear static mapping improves over `L` without temporal sequence modeling |
| **Stage 5** | **Temporal TCN / GRU** | Tests whether recurrent/convolutional temporal dynamics over `[0..t_dec]` improve over MLP |
| **Stage 6** | **Calibrated Uncertainty Model** (conformal / ensemble trust at `t_dec`) | Must achieve `ECE <= 0.10` and dominate constant-probability risk-coverage before `t_slip` |
| **Stage 7** | **HCTT-256** (`hctt.py`, 6-layer transformer) | Authorized **only after** Stages 1–6 establish a clear, falsifiable gap and `D-01`–`D-04` + `TRAINING_PERMITTED = 1` are approved |

---

## 2. Simulator & Engineering Prerequisites (`PROPOSED`)

1. Implement and register the two-phase `(t_probe..t_dec -> held-out challenge)` simulator episode generator with `scenario_id`, `generator_cluster_id`, `simulator_version`, `physics_config_sha256`, and `initial_condition_metadata` (`PROPOSED`).
2. Implement append-only `t_dec` decision logging and `PROBE_CONTAMINATED` (`>= 1.0e-4 m/s`) filtering (`PROPOSED`).
3. Authorize `N = 240` blind holdout generation (`NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED`).
