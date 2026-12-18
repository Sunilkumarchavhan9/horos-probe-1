# PROBE-1-EXP-001 — Action-Conditioned Physical Dynamics Prediction

## 1. Research Question
Can a learned action-conditioned world model $f_\theta(x_t, u_{t:t+H-1}, c_t)$ accurately predict multi-step robot-object physical interactions (`x_hat[t+1:t+H]`) across held-out physical parameters without memorizing trajectory IDs or environment configurations?

## 2. Predictive Formulation
$$\hat{x}_{t+1:t+H} = f_\theta(x_t, u_{t:t+H-1}, c_t)$$

- **State ($x_t$, 37D canonical):** joint positions (`7`), joint velocities (`7`), end-effector pose+vel (`10`), object pose+vel (`10`), contact net force (`3`, masked when unavailable).
- **Actions ($u_{t:t+H-1}$, 7D):** `joint_pos_target_rad` aligned causally at `control_hz = 20`.
- **Physical Context ($c_t$, 8D):** `object_mass_kg`, `static_friction`, `dynamic_friction`, `peg_radius_m`, `peg_length_m`, `hole_radius_m`, `initial_alignment_offset_m[0:2]`.

## 3. Experimental Protocol
- **Splits:** Strictly disjoint by `environment_config_hash` (train / validation / held-out test).
- **Normalizer:** `TrainOnlyNormalizer` fitted exclusively on training windows.
- **Baselines:**
  1. `persistence`: repeats last observed state $x_t$.
  2. `simple_linear`: ridge-regressed one-step linear dynamics rolled out over $H$.
  3. `probe1_world_model`: modular GRU / Transformer / Residual-MLP `Probe1PyTorchWorldModel` with Gaussian uncertainty, contact-mode, and conditional failure-risk heads.
- **Metrics:** 1-step & multi-step MSE/RMSE, EE & object position/geodesic rotation error, contact-mode accuracy, conditional risk F1 (only when positive & negative labels exist), Gaussian NLL & empirical 1$\sigma$/2$\sigma$ calibration, and per-config held-out generalization.

## 4. Online Physical-Context Adaptation (Experimental)
Implemented in `probe1_context_adaptation.py` (`OnlineContextAdapter`): keeps model weights frozen, detects prediction mismatch, updates a bounded `delta_c` within `max_context_delta_norm`, re-evaluates candidate actions, and logs every adaptation event.

## 5. Claims Policy
No generalization or benchmark claims are valid until EXP-001 produces a validated HDF5 dataset (`collection_manifest.json` + SHA-256) and held-out test evaluation completes.
