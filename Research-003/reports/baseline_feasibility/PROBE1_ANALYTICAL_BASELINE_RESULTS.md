# PROBE-1 — Analytical Baseline Results (CPU, Unmodified)

**Executed:** Offline on CPU using `build_predictor()` and `evaluate_multi_horizon()` directly. Zero fitted parameters, zero model changes.  
**Windows per episode:** `76` (`history_len=10, horizon=20, stride=5`).

## Joint Position RMSE (`rad`) / Peg-Tip FK RMSE (`mm`)

### `ep00` (`p16_nominal_approach_00.json`, `T=400`, `cf_max=12.49 N` — note FK vs sim mismatch `0.3454 m`)
| Model | H=1 (10 ms) | H=3 (30 ms) | H=5 (50 ms) | H=10 (100 ms) | H=20 (200 ms) |
|---|---|---|---|---|---|
| `constant_velocity` | `0.00004` / `0.02 mm` | `0.00023` / `0.10 mm` | `0.00062` / `0.26 mm` | `0.00221` / `0.97 mm` | `0.00672` / `3.10 mm` |
| `diagonal_effective` | `0.00111` / `0.65 mm` | `0.00124` / `0.79 mm` | `0.00170` / `1.32 mm` | `0.00398` / `3.69 mm` | `0.00859` / `8.20 mm` |
| `coupled_effective` | `0.00111` / `0.65 mm` | `0.00124` / `0.79 mm` | `0.00170` / `1.32 mm` | `0.00398` / `3.69 mm` | `0.00859` / `8.20 mm` |
| `lagrangian_franka` | `0.00111` / `0.65 mm` | `0.00120` / `0.71 mm` | `0.00145` / `0.95 mm` | `0.00271` / `2.54 mm` | `0.00713` / `7.92 mm` |

### `ep01` (`p16_nominal_approach_01.json`, `T=400`, `cf_max=496.85 N`, FK vs sim **`0.0000 m`**)
| Model | H=1 (10 ms) | H=3 (30 ms) | H=5 (50 ms) | H=10 (100 ms) | H=20 (200 ms) |
|---|---|---|---|---|---|
| `constant_velocity` | `0.00008` / `0.03 mm` | `0.00046` / `0.22 mm` | `0.00097` / `0.50 mm` | `0.00315` / `1.60 mm` | `0.00993` / `5.05 mm` |
| `diagonal_effective` | `0.00154` / `0.62 mm` | `0.00164` / `0.66 mm` | `0.00193` / `0.83 mm` | `0.00321` / `1.72 mm` | `0.00587` / `3.82 mm` |
| `coupled_effective` | `0.00154` / `0.62 mm` | `0.00164` / `0.66 mm` | `0.00193` / `0.83 mm` | `0.00321` / `1.72 mm` | `0.00587` / `3.82 mm` |
| `lagrangian_franka` | `0.00154` / `0.62 mm` | `0.00172` / `0.69 mm` | `0.00214` / `0.87 mm` | `0.00309` / `1.53 mm` | **`0.00424` / `3.13 mm`** |

### `smoke_22` / `smoke_24` / `smoke_26` (`T=400` each, `dq` FD-estimated, no contact force)
| Episode | Model | H=1 tip | H=5 tip | H=10 tip | H=20 tip |
|---|---|---|---|---|---|
| `smoke_22` | `constant_velocity` | `0.07 mm` | `0.45 mm` | `1.52 mm` | `5.22 mm` |
| `smoke_22` | `diagonal_effective` / `coupled_effective` | `0.64 mm` | `0.76 mm` | `1.28 mm` | **`3.03 mm`** |
| `smoke_22` | `lagrangian_franka` | `0.64 mm` | `0.86 mm` | `2.03 mm` | `7.09 mm` |
| `smoke_24` | `constant_velocity` | `0.07 mm` | `0.42 mm` | `1.34 mm` | `4.40 mm` |
| `smoke_24` | `diagonal_effective` / `coupled_effective` | `0.69 mm` | `0.82 mm` | `1.42 mm` | **`3.34 mm`** |
| `smoke_24` | `lagrangian_franka` | `0.69 mm` | `0.75 mm` | `1.32 mm` | `4.03 mm` |
| `smoke_26` | `constant_velocity` | `0.07 mm` | `0.41 mm` | `1.34 mm` | `4.51 mm` |
| `smoke_26` | `diagonal_effective` / `coupled_effective` | `0.52 mm` | `0.63 mm` | `1.27 mm` | **`3.62 mm`** |
| `smoke_26` | `lagrangian_franka` | `0.52 mm` | `0.75 mm` | `2.12 mm` | `8.23 mm` |

## Key Empirical Findings
1. **Short horizon (`H=1..5`, 10–50 ms):** `constant_velocity` beats all 3 uncalibrated physics models (`0.02–0.50 mm` vs `0.52–1.32 mm`), indicating initial-step dynamics offset/mismatch in the analytical PD/inertia defaults.
2. **Long horizon (`H=20`, 200 ms):** Action-conditioned physics models beat `constant_velocity` on 4 of 5 episodes (`ep01`: `lagrangian_franka` **`3.13 mm`** vs `5.05 mm`; `smoke_22/24/26`: `diagonal_effective` **`3.03–3.62 mm`** vs `4.40–5.22 mm`).
3. **`coupled_effective == diagonal_effective` identically** across every episode and horizon because default `CoupledFrankaPlantConfig()` has zero off-diagonal coupling/Coriolis terms until calibrated.
4. **Contact spikes remain unmodeled:** `ep01` hits **`496.85 N`** peak wall force with zero contact-force input in any baseline.
