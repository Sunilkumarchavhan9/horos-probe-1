# HOROS PROBE-1 — 3D Dataset & Benchmark Specification

**Branch:** `research/probe1-frontier-3d-world-model`  
**Status:** Specification Only (No Data Collection or Split Modification Authorized)

---

## 1. Required Data Modalities

Each episode $\tau$ in the 3D benchmark must record synchronized streams at fixed control frequency (matching Stage 3/4 temporal alignment):
1. **Visual / 3D Perception:** Synchronized RGB-D frames (wrist + fixed workspace views), camera intrinsics $K$, and calibrated extrinsics $T_{\text{cam}}^{\text{base}}$.
2. **Robot & Action State:** Joint positions $q_t$, joint velocities $\dot{q}_t$, end-effector pose/twist, and commanded actions $a_t$ (with URDF forward-kinematics alignment).
3. **Force/Torque Grounding:** 6-axis wrist F/T wrench $w_t \in \mathbb{R}^6$ in tool/base frame.
4. **Privileged Simulation Audit Targets (Train/Val/Calib Audit Only, Never Model Inputs):**
   - Ground-truth 3D object poses, meshes, and dense 3D point trajectories,
   - Contact-pair locations, contact normals, and 5-class operational modes (`Free`, `FirstContact`, `Sticking`, `Sliding`, `Impact`),
   - Ground-truth physical parameters ($\mu$, mass $m$, compliance/stiffness),
   - Counterfactual paired rollouts (identical initial state + action sequence with perturbed $\mu'$ or $m'$).

---

## 2. Governance & Split Isolation Rules

Preserve the strict 5-way split firewall established in PROBE-1:
- **Train Split:** Normalization statistics, class weights, and model training only.
- **Validation Split:** Model selection and scientific diagnostics only.
- **Calibration Split:** Post-training conformal quantile and trust calibration **only** (never touched during training or architecture search).
- **Test / Private / Blind Holdout Splits:** Strictly locked behind single-use human-approved evaluation gates.

---

## 3. Benchmark Suite & Metrics

| Benchmark Axis | Primary Metrics | Target Failure Modes Addressed (from Exp 3B) |
| :--- | :--- | :--- |
| **3D Geometric Rollout** | Per-point L2 displacement error, Chamfer Distance, Hausdorff Distance at `H=1, 3, 5, 10, 20` | 3D spatial grounding beyond 1D state vectors |
| **Force-Grounded Dynamics** | 6-axis Wrench MSE (`H=1..20`), peak-force error at `FirstContact` & `Impact` | `39.6×` wrench error spike at contact transitions |
| **Contact Mode & Slip** | Macro-F1, `FirstContact` F1, `Sliding` F1, `Impact` F1, mode ECE/Brier | `peg_in_hole` `Sliding` F1 (`0.2851` vs `0.4954` in `v1`) |
| **Physical System ID** | Friction $\mu$ $R^2$ / RMSE, Mass $m$ $R^2$ / RMSE, cross-task invariance | Constant-mass drift (`0.0613` RMSE in Exp 3B) |
| **Counterfactual Reasoning** | $\Delta \hat{x}(\text{do}(\mu'))$ & $\Delta \hat{w}(\text{do}(\mu'))$ accuracy vs. paired counterfactual sim rollouts | Causal $\mu$/mass disentanglement |
| **Uncertainty & Calibration** | OOD AUROC, AURC, uncertainty-error correlation, empirical split-conformal coverage ($1-\alpha$ under exchangeability / stated shift assumptions) | Uncalibrated `UNCALIBRATED_PRETRAINING` state |
