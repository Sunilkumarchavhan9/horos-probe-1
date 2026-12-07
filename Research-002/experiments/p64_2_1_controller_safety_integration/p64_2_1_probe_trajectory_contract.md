# P64.2.1 Probe Trajectory Contract

## 1. Paired Loading / Unloading Vertical Schedule

In `CompliantPreLiftContactEnv.step()`, `pad_stretch_m` accumulates `arm_dz_m` across steps. To prevent cumulative vertical drift across repeated cycles, `P1SafeActiveProbeConfig` requires an even `probe_period_steps >= 2` (`half_period = probe_period_steps // 2`), and `P1SafeActiveProbeController` executes:
- **Loading half (`t % period < half_period`):** `arm_dz = +min(vertical_micro_lift_mm / half_period, remaining_headroom)` when `max_shear_force_n < soft_shear_margin_n`, else `0.0`.
- **Unloading half (`t % period >= half_period`):** `arm_dz = -min(vertical_micro_lift_mm / half_period, max(0.0, cumulative_vertical_command_mm))`.

## 2. Invariants Verified by Synthetic Multi-Cycle Tests

- Cumulative vertical command stays within `[0.0, vertical_micro_lift_mm]` and returns to `0.0` at every cycle boundary (`t = 7, 15, 23, ...`).
- `P0PassiveHoldController` remains unchanged (`np.zeros(5)`).
- No new physical safety thresholds were introduced.
