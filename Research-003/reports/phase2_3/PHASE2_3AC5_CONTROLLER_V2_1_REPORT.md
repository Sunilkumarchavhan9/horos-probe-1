# HOROS PROBE-1 — Phase 2.3AC.5 Controller v2.1 Design & Offline Qualification

**Date:** 2026-12-29
**Branch:** `research/probe1-p23-live-isaac-qualification`
**Live forensic trigger:** `phase23ac-arm-b-02` (`fc-01MB19ZB7X1ZCQ4VQCD11RMHKV`, step `171`, `panda_joint4 LOWER`, `q=-3.0718007 rad` vs `-3.0718000 rad`, `margin=-7.15e-7 rad`, `peg_tip=[0.120154, -0.001096, 0.038282]`)

## 1. Confirmed Root Cause
- Analytical DH FK matched the live abort position to `~10 µm` (`FK(q_abort) = [0.12015, -0.00110, 0.03828]` vs live `[0.12015, -0.00110, 0.03828]`).
- `v2.0` removed `v1`'s lag-bounded `self._q_ref` integration (losing PD lead against gravity/inertia) while commanding aggressive downward hover descent (`kp_z=8.0, z_step_limit=0.0025 m`) with zero joint-limit repulsion.
- Under live PhysX tracking lag, `panda_joint2` rose from `-0.569` to `-0.201 rad` (`+0.368 rad`) and `panda_joint4` folded from `-2.810` straight into its `-3.0718 rad` lower hard stop, pulling the peg **`219 mm` backward** in `-X` (`0.339 m → 0.120 m`).

## 2. `probe1_controller_v2.1` Architecture (Isolated Module)
File: [`franka_peginhole_controller_v2_1.py`](../../src/probe1_3d/franka_peginhole_controller_v2_1.py) (`v1` and `v2.0` untouched):
1. Restored lag-bounded `self._q_ref` integration (`q_ref_lag_limit_rad = 0.03`).
2. XY-priority bounded altitude hold (`kp_z = 3.0`, `z_step_limit_m = 0.0010 m` vs `v2.0`'s `kp_z = 8.0, 0.0025 m`).
3. Nullspace joint-limit soft-margin repulsion (`joint_limit_soft_margin_rad = 0.15`, `gain = 2.0`) plus posture regularization (`nullspace_posture_gain = 0.5`).
4. Persistent radial-divergence abort (`max_divergence_m = 0.10 m` beyond initial radial error) so backward drift fails closed immediately.
5. Preserved `ALTITUDE_SAFETY_LIFT`, strict fine-alignment + lateral settling gate, bounded recovery cycles (`max_recovery_cycles = 5`), and all official Franka limits.

## 3. Comparison Summary (`v1` vs `v2.0` vs `v2.1`)
| Feature | `v1` (Smoke-25) | `v2.0` | `v2.1` |
|---|---|---|---|
| `self._q_ref` lag-bounded lead | Yes (`0.03 rad`) | **No** (removed) | **Yes** (`0.03 rad`) |
| Closed-loop altitude hold during XY approach | No (`dz=0.0`) | Yes (`kp_z=8.0, 2.5 mm/step`) | **Yes** (`kp_z=3.0, 1.0 mm/step`) |
| Joint-limit soft-margin repulsion | No | No | **Yes** (`0.15 rad` margin) |
| Posture regularization gain | `1.5` | `0.0` | **`0.5`** |
| Radial divergence fail-closed abort | No | No | **Yes** (`+0.10 m`) |
| Live `phase23ac` outcome | `CONTACT_BLOCKED_INSERTION` (`ep01`) | `ABORTED_JOINT_LIMIT_VIOLATION` (`step 171`) | Pending live approval |

## 4. Next Controlled Step (Not Executed)
- Wire `probe1_controller_v2_1` into `build_controller_for_version()` / `modal_sim_app.py` and run one bounded live diagnostic (warm L40S est. **`~$0.04`**, max `600s`) only after explicit owner approval.
