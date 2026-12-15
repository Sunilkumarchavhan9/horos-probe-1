# HOROS PROBE-1 — Benchmark & Evaluation Protocol

**Evaluation Engine:** `Research-003/src/probe1_3d/experiment01_protocol.py` (`evaluate_world_model_predictions`)

---

## 1. Mandatory Evaluation Metrics (Never Training Loss Alone)
1. **State & Rollout Error:** Next-step (`H=1`) and multi-step (`H=3, 5, 10, 20`) MSE/RMSE on unseen test configurations.
2. **Position & Orientation Error:** End-effector & object translation error (meters) and quaternion geodesic error (radians).
3. **Contact-Event Classification:** Precision, Recall, and Macro-F1 over `operational_mode` ($0\dots4$).
4. **Failure Prediction & Uncertainty Calibration (where labels exist):** AUROC, AUPRC, Expected Calibration Error (ECE), NLL, and uncertainty-error Spearman correlation.
5. **Generalization Regimes:** Held-out `10`-configuration test split + shifted physical parameters (mass, friction, hole clearance).
6. **Recovery Success Rate (Deferred):** Evaluated only after recovery-labelled trajectories are collected.

## 2. Baseline Comparison Ladder
1. `PersistenceZeroDeltaBaseline`
2. `Probe1PyTorchWorldModel(architecture="residual_mlp")`
3. `Probe1PyTorchWorldModel(architecture="gru")`
4. `Probe1PyTorchWorldModel(architecture="transformer")`
5. `HCTT256BaselineWrapper` / `HCTT256Exp01Adapter` (frozen Research-002 baseline, non-privileged `15D` adapter)
