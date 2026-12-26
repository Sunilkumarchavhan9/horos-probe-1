# HOROS PROBE-1 — Phase 1.4 Smoke-26 Reproduction Report

**Held-Out Fold:** Exp A (fit on Smoke-22 + Smoke-24; evaluate on held-out Smoke-26)  
**Comparison Plots:** `Research-003/frontier_3d_world_model/phase14_plots/coupled_plant_j0_j2_j6_smoke26.svg`, `coupled_plant_cartesian_smoke26.svg`

---

## 1. Key Smoke-26 Diagnostics (Held-Out)

| Diagnostic | Observed Smoke-26 | `A_pd_lag` | `B_pd_lag_friction` | `C_diagonal_calibrated` | `D_coupled_articulation` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `J0 / J2 / J6` saturation steps | **`261 / 133 / 261`** | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** |
| J6 final-1s drift (rad) | **`-0.026545`** | `-0.032797` | `-0.033143` | `-0.018933` | `-0.035243` |
| Minimum XY error (mm) | **`9.532`** | `6.922` | `4.548` | `1.444` | `1.500` |
| Final XY error (mm) | **`9.930`** | `18.697` | `17.671` | **`12.456`** | `13.201` |
| Peak XY error (mm) | `162.062` | — | — | — | `161.910` |
| Cartesian XY RMSE (mm) | — | `18.1409` | `18.2749` | **`16.2784`** | `18.1230` |

### Per-Joint Held-Out Position RMSE — Model D (`D_coupled_articulation`)
- `J0`: `0.028573 rad` (MAE `0.024806`)
- `J1`: **`0.004888 rad`** (MAE `0.003409`)
- `J2`: `0.025825 rad` (MAE `0.021489`)
- `J3`: **`0.004019 rad`** (MAE `0.003126`)
- `J4`: `0.013034 rad` (MAE `0.011523`)
- `J5`: **`0.002133 rad`** (MAE `0.001078`)
- `J6`: `0.027086 rad` (MAE `0.023587`)

**Conclusion:** Under strict leakage-free LOSO with exact model consistency, **none** of Models A–D reproduce Smoke-26's `[261, 133, 261]` `J0/J2/J6` lag-clamp saturation. The pitch joints (`J1/J3/J5`) fit cleanly (`0.002–0.005 rad`), while `J0/J2/J6` remain systematically mismatched — confirming that live Isaac Lab actuator/effort/velocity telemetry is required before proposing any controller patch.
