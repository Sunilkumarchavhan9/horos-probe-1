# PROBE-1 — Data and Training Evidence Audit

## Tracked Checkpoints & Training Evidence
- **`Research-002/`:** **33 tracked `.pt` checkpoints**
  - `32` Phase 3.4 checkpoints (`b1_deterministic`, `b2_probabilistic`, `b3_ensemble`, `b3_member_0..4` × 2 tasks × 2 policies), `phase34_training_report.json` (`15.12 s`, disjoint seed audit `0` overlap).
  - `1` P4-T3 compliance-estimation MLP (`best_p4_t3_mlp.pt`, `35` epochs, `24,747` train / `5,273` val, `best_val_margin_mae = 0.1297`, `29.41 s`).
- **`Research-003/`:** **ZERO trained `.pt`/`.pth` checkpoints, ZERO training logs, ZERO loss curves.** `FrankaHCTTWorldModel` and `Probe1PyTorchWorldModel` are implemented and unit-tested only.

## Datasets
- **Real physical robot data:** **NONE** (0 episodes).
- **Simulator / synthetic data:**
  - `Research-002/datasets/`: `12` audited `.npz` archives (`700` episodes, `22,993` transitions, 100% SHA-256 match) + `1,000` `stage3_production` `.npz` files (`15-D` state / `6-D` action — incompatible drop-in with Franka `7-DoF`).
  - `Research-003/` tracked: CSV summaries only (`phase23v_ep00_trajectory_metrics.csv`, `phase23z_ep01_trajectory_metrics.csv`, `per_episode_metrics.csv`).
  - `Research-003/experiments/` (untracked local): `5` raw 400-step `100 Hz` simulator episodes (`ep00`, `ep01`, `smoke_22/24/26`).
    - `ep00`: `cf_nonzero=15`, `cf_max=12.49 N`, **FK vs sim mismatch `0.3454 m` mean**.
    - `ep01`: `cf_nonzero=79`, **`cf_max=496.85 N`**, **FK vs sim exact `0.0000 m`**.
    - `smoke_22/24/26`: `dq` FD-estimated, `contact_force_n=UNAVAILABLE`.
    - All 5: `wrench_6d=None`, no tactile sensor data.

## Can Current Data Train a Contact-Aware Franka 7-DoF World Model?
**No.** Five single-seed/untracked V1/Smoke episodes with zero 6-D wrist wrench and no V2.1 500 Hz wall-force telemetry cannot train or validate a generalizable contact-aware world model.
