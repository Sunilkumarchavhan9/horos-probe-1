# PROBE-1 — Next Experiment Recommendation

## Concrete Decision: **Acquire the single 200-step V2.1 diagnostic (`phase23ac13-v21-telemetry-01`) first — after owner authorization**

### Why NOT train HCTT-256 yet
- Only `5` local untracked simulator episodes exist (`2` V1 `p23p` + `3` Smoke); **zero** V2.1 episodes and **zero** multi-seed train/eval splits exist.
- Default `coupled_effective` is uncalibrated (identical to `diagonal_effective`), and analytical baselines ignore contact force entirely (even though `ep01` exhibits a `496.85 N` contact spike).
- `ep00` has a `0.3454 m` FK-vs-sim peg-tip discrepancy (resolved to `0.0000 m` in `ep01`).

### Minimum Next Step Sequence
1. **Owner clears AC.18 items:** accept NVIDIA Isaac Sim 5.1.0 EULA and authorize the single bounded 200-step diagnostic (`phase23ac13-v21-telemetry-01`, `p16_nominal_approach_v2_00`, `probe1_controller_v2_1`, `retries=0`, `TRAINING_PERMITTED=0`, `PERSISTENCE_ENABLED=0`).
2. **Verify live V2.1 telemetry:** confirm `fk_vs_sim ≈ 0.0 m`, 500 Hz `force_matrix_w` substep coverage, continuous peg orientation, and post-step altitude tracking on Isaac Sim 5.1.0.
3. **Run fast baseline benchmark (offline CPU):** compare calibrated `coupled_effective` vs `lagrangian_franka` vs `constant_velocity` (using the **exact** measured numbers in `PROBE1_ANALYTICAL_BASELINE_RESULTS.md` as the floor) before collecting a multi-seed V2.1 dataset or training `FrankaHCTTWorldModel`.
