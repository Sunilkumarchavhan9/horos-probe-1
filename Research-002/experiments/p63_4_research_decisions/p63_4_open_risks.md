# HOROS PROBE-1 — P63.4 Open Risks Register

1. **Sim-to-Real Gap:** All locally available trajectory datasets (`phase3_4`, `phase3_7_2`, `stage3_production`, `prelift_long`) are pure-Python CPU simulations; zero Isaac Sim, PhysX 5, or physical robot trials exist in the workspace.
2. **Untrained Model Weights:** Neither `HCTTWorldModel` nor `HCTTNWorldModel` has trained weights on disk (`TRAINING_PERMITTED = 0`).
3. **Class Imbalance on Transient Modes:** Stage 3.3 `FirstContact` (`2.24%`) and `Impact` (`1.55%`) are rare transients; `Macro-F1 >= 0.85` may be infeasible without dual-gate (`0.800/0.850`) sign-off (`D-02`).
4. **Acceleration Estimation Noise for Mass ID:** Without direct object acceleration sensors, finite-differenced acceleration amplifies sensor noise, risking false `UNIDENTIFIABLE` or noisy $R^2$ (`D-03`).
5. **HCTT-N Data & Action Blockers:** Zero `12D/21D` episodes exist locally, and `HCTT-N` lacks a neural `inertia` head (`D-05`, `D-06`).
6. **GR00T-G1 Tactile & Acquisition Gap:** Zero `.h5` files exist locally, and GR00T-G1 contains no tactile or wrist F/T sensors (`D-07`).
