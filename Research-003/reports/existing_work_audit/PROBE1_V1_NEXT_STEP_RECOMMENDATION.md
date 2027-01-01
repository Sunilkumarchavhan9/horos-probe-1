# PROBE-1 — V1 Next-Step Recommendation

## Ranked Engineering Priorities

1. **[P0 — Highest Priority] Run the single owner-authorized 200-step V2.1 live diagnostic (`phase23ac13-v21-telemetry-01`)**
   - *Reuses:* AC.12 telemetry (`probe1_p23p_single_episode_v1.1`), AC.13 config, AC.14/15 gates, Modal SDK `1.7.1`.
   - *Missing:* Owner EULA acceptance + explicit launch authorization.
   - *Why first:* Every downstream step (plant calibration, dataset collection, HCTT-256 training) depends on proving live Isaac Sim 5.1.0 emits valid 500 Hz `force_matrix_w`, continuous peg orientation, post-step altitude, and `fk_vs_sim ≈ 0.0 m`.
   - *Files:* No new code required (existing `Research-003/scripts/modal_sim_app.py`).
   - *Success metric:* `DIAGNOSTIC_COMPLETED_GRACEFUL`, `200` control / `1000` physics substeps, zero fabricated zeros, valid timestamps, `persisted=false`.

2. **[P1] Consolidate onto ONE world-model stack (`FrankaHCTTWorldModel`)**
   - Archive/freeze duplicate `Probe1PyTorchWorldModel` (`34/37-D`) paths so all future V2.1 data, calibration, and training target a single canonical `franka_7dof_joint_state_v1.0` contract.

3. **[P2] Calibrate `coupled_effective` on live V2.1 data & beat the `3.03–3.82 mm` (`H=20`) CPU baseline floor**
   - *Reuses:* `baselines_and_eval.py` + `calibrate_coupled_franka_plant.py`.
   - *Success metric:* Outperform `constant_velocity` (`H=1..5`) and uncalibrated `lagrangian_franka` (`H=20`: `3.13 mm` on `ep01`).

4. **[P3] Collect a disjoint multi-seed V2.1 pool (`>= 100` episodes) & train `FrankaHCTTWorldModel`**
   - *Blocked on:* P0, P1, P2, and explicit owner approval of the 7 safety thresholds + `TRAINING_PERMITTED=1`.
