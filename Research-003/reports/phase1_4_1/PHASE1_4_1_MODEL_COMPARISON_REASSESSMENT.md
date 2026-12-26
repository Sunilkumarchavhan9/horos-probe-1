# HOROS PROBE-1 — Phase 1.4.1 Model Comparison Reassessment

**Verdict:** **`MODEL_D_NOT_PREDICTIVELY_BETTER`** *(exploratory; `N = 3` episodes)*

- **Held-out joint position RMSE:** Model C (`diagonal_calibrated`, refit per fold) beats Model D (`coupled_articulation`) on **all 3 folds** (`0.01786 vs 0.01864`, `0.01846 vs 0.02089`, `0.01531 vs 0.03219 rad`).
- **Held-out Smoke-22 stability:** Model D degrades sharply (`vel RMSE 0.1779 vs 0.0651 rad/s`, `cart XY RMSE 24.09 vs 14.90 mm`).
- **Held-out Smoke-26 tracking-error threshold occupancy `[J0, J2, J6]`:** None of Models A–D reproduce `[261, 133, 261]` (`[0, 0, 0]` for all four).
- **Only isolated wins for Model D:** slight velocity RMSE improvement on Smoke-26 (`0.04688 vs 0.04826 rad/s`) and slight Cartesian RMSE improvement on Smoke-24 (`12.89 vs 12.99 mm`).
- **Scientific decision:** Do **not** replace Model C with Model D or tune the controller based on the ill-conditioned effective coupled fit. Capture live `FRANKA_PANDA_CFG` + `applied_joint_efforts_nm` + raw `100 Hz` `joint_vel` telemetry via `live_actuator_telemetry.py` (`v1.1`).
