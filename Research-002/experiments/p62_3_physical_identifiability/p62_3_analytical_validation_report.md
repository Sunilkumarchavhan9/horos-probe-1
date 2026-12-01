# HOROS PROBE-1 — P62.3 Analytical Validation Report

## 1. Execution Summary

- **Focused P62.3 Suite (`test_p62_3_physical_identifiability.py`):** **11 passed in 1.45s** (WSL2, `Python 3.10.12`, `pytest 9.2.0`, `torch 2.14.1+cpu`).
- **Combined P62.1 + P62.2 + P62.3 Run:** **37 passed in 2.38s**.
- **Full `Research-002/tests` Regression Run:** **667 passed, 6 failed** (zero failures in `P62.1`, `P62.2`, `P62.3`, `P43`, or `P58–P61`; the 6 pre-existing failures are WSL2/Python 3.10 environment mismatches: `test_p39` Python 3.10 `int in IntEnum`, `test_p57::test_02` older `cryptography` `public_bytes_raw()`, and 4 `P55/P56/P57` `/proc/1/root` / capability isolation checks under local WSL2).

## 2. Analytical Scenarios & Tolerances

| Workstream | Scenario | Analytical Reference | Estimate / Outcome | Tolerance / Criteria |
|---|---|---|---|---|
| **Friction** | Sticking & ramp without slip | $\mu_{\text{bound}} = 0.30, 0.55$ | `0.30`, `0.55` (`LOWER_BOUND`) | `abs=1e-6` |
| **Friction** | Genuine sticking $\to$ incipient slip | $\mu_s = 0.62$ | `0.62` (`IDENTIFIED`) | `abs=1e-6` |
| **Friction** | Slow sliding (no transition) | Static $\mu_s$ unverified | `PARTIALLY_IDENTIFIABLE` | Never `IDENTIFIED` |
| **Friction** | Gross sliding | Kinetic ratio `0.45` | `0.45` (`PARTIALLY_IDENTIFIABLE`) | `abs=1e-6` |
| **Friction** | Low $F_n$, unstable $F_n$, no history, unsync, high noise, contact loss | Rejected | `UNIDENTIFIABLE` / `INVALID_MEASUREMENT` | Exact status match |
| **Mass** | Static gravity & 3D accel + $F_{\text{ext}}$ | $m = 1.75$ kg | `1.75` kg (`IDENTIFIED`) | `rel=1e-6` |
| **Mass** | Noisy 3D observations ($\sigma_F = 0.05$ N) | $m = 1.75$ kg | Within $3.5\,\sigma_{\text{OLS}}$ | Exact OLS SE bound |
| **Mass** | `SENSOR_FRAME` $90^\circ$ rotation | $m = 2.0$ kg | `2.0` kg (`IDENTIFIED`) | `rel=1e-6` |
| **Mass** | Missing accel, bad $g$, bad frame, unobserved $F_{\text{ext}}$, free-fall | Rejected | `UNIDENTIFIABLE` / `INVALID_MEASUREMENT` | Exact status match |
| **Inertia** | Diagonal & full non-diagonal symmetric tensors | Exact $3 \times 3$ $\mathbf{I}$ | Exact recovery (`rank=6`) | `atol=1e-8` |
| **Inertia** | Noisy Euler torques ($\sigma_\tau = 0.002$ N$\cdot$m) | 6-param $\boldsymbol{\theta}$ | Within $4.0\,\sigma_{\text{OLS}}$ | Exact OLS SE bound |
| **Inertia** | 1-axis excitation, zero $\alpha$, missing $\tau/\omega/\alpha$, bad frame, $T=1$, nonphysical $\mathbf{I}$ | Rejected | `inertia_identifiable=False` | Exact rejection |
| **Mass vs Inertia** | Vertical micro-lift | $m=1.0$ kg, no $\tau,\omega,\alpha$ | `mass_identifiable=True`, `inertia_identifiable=False` | Exact separation |
| **Compliance** | Preloaded incremental stiffness | $k_c = 4.0$ N/mm | `4.0` N/mm (`IDENTIFIED`) | `abs=1e-6` |
| **Compliance** | Commanded disp fallback / single snapshot / near-zero / contact loss / unsync / nonlinear | Exact classification | `PRIOR_OR_FALLBACK`, `UNIDENTIFIABLE`, `INVALID_MEASUREMENT`, `locally_linear=False` | Exact status & $R^2$ |
| **Geometry** | Missing vs origin, non-finite, `OBJECT_ORIGIN` guard, frame transforms, v1.0.0 dict round-trip | Exact validity & coords | `MISSING`/`VALID_MEASURED`/`INVALID` | `atol=1e-6` |
