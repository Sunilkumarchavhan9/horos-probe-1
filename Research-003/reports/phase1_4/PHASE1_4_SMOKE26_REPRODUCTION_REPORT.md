# HOROS PROBE-1 — Phase 1.4 Smoke-26 Reproduction Report (Isolated Run)

**Held-Out Fold:** Exp A (fit on Smoke-22 + Smoke-24; evaluate on held-out Smoke-26)  
**Plots:** `Research-003/reports/phase1_4/coupled/coupled_plant_j0_j2_j6_smoke26.svg`, `coupled_plant_cartesian_smoke26.svg`

- **Observed Smoke-26:** `sat [J0, J2, J6] = [261, 133, 261]`, `J6 final-1s drift = -0.026545 rad`, `min XY = 9.532 mm`, `final XY = 9.930 mm`.
- **Model D (effective coupled approximation, held-out):** `sat = [0, 0, 0]`, `J6 final-1s drift = -0.035243 rad`, `min XY = 1.500 mm`, `final XY = 13.201 mm`, `Cart XY RMSE = 18.1230 mm`, `Vel RMSE = 0.046875 rad/s`.
- **Per-joint position RMSE (Model D, held-out):** `J0=0.028573`, `J1=0.004888`, `J2=0.025825`, `J3=0.004019`, `J4=0.013034`, `J5=0.002133`, `J6=0.027086 rad`.
- **Finding:** Pitch joints (`J1/J3/J5`) fit cleanly (`0.002–0.005 rad`), while **none** of Models A–D reproduce `[261, 133, 261]` saturation on `J0/J2/J6`.
