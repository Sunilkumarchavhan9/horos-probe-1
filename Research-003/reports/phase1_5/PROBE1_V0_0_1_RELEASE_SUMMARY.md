# HOROS PROBE-1 v0.0.1 — Release Plan, Model Card, Data Card & Limitations

- **Status:** **`INFERENCE_INFRASTRUCTURE_READY_TRAINING_BLOCKED`**
- **Integrated Package:** `Research-003/src/probe1_world_model/` (`dataset_adapter.py`, `baselines_and_eval.py`, `predict.py`)
- **Available Runnable Predictors (CPU, deterministic, no `torch` needed):**
  - `constant_velocity` (action-blind reference; correctly **fails** counterfactual action-conditioning test)
  - `diagonal_effective` (`CoupledFrankaPlant`, uncoupled)
  - `coupled_effective` (`CoupledFrankaPlant`, coupled — **effective approximation**, poorly identifiable)
  - `lagrangian_franka` (`FrankaRigidBodyDynamics`, Christoffel-derived from pinned `franka_ros@ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98`)
- **Inference Demo Command:**
  ```powershell
  $env:PYTHONPATH = "Research-003/src"
  .\.venv\Scripts\python.exe -m probe1_world_model.predict `
    --model diagonal_effective `
    --input path/to/state_and_actions.json `
    --horizon 20 `
    --output-dir outputs/probe1_v0_0_1
  ```
- **Why Training Is Blocked:**
  1. `TRAINING_PERMITTED = 0` and `EXECUTION_AUTHORIZED = 0` in `Research-002/src/world_model_vnext/runner.py`.
  2. No HCTT-256 `.pt` checkpoint exists locally; `torch` is not installed in `.venv`.
  3. HCTT-256's locked 15-D/6-D interface does not match 7-DoF Smoke-22/24/26 without schema bridging.
  4. Only 3 simulator Smoke episodes exist locally (no physical hardware validation; no live `FRANKA_PANDA_CFG` or `applied_joint_efforts_nm`).
- **Disclosed Limitations:** Simulator-only evidence; uncalibrated gain-perturbation uncertainty baseline (`calibrated: false`); no real-world generalization claims; no frontier superiority claims.
