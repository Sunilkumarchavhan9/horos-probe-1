# PROBE-1 — Implementation and Model Status

## Model Architectures Actually Implemented

| Model / Class | Path | Type | State / Action Dim | Multi-Step | Uncertainty | Contact Force / Mode | Trained Checkpoint? |
|---|---|---|---|---|---|---|---|
| `FrankaHCTTWorldModel` | `Research-003/src/probe1_world_model/franka_hctt_world_model.py` | Neural (RoPE causal Transformer, reuses `Research-002` HCTT-256) | `14-D` (`q`, `dq`) / `7-D` (`q_target`) + optional masked `6-D` wrench | Yes (`1..20`) | Heteroscedastic `state_logvar_head` | Optional masked input only; **does not predict force/mode** | **NO** |
| `Probe1PyTorchWorldModel` | `Research-003/src/probe1_3d/probe1_pytorch_world_model.py` | Neural (`residual_mlp` / `gru` / `transformer`) | `34-D` or `37-D` / `7-D` + `context_dim=8` | Yes (`H=10`) | Probabilistic head (`min_std=1e-4`) | `num_modes=5` head | **NO** |
| `constant_velocity` | `Research-003/src/probe1_world_model/baselines_and_eval.py` | Analytical baseline | `7-D` `q, dq` (ignores actions) | Yes | None | No | N/A |
| `diagonal_effective` | `baselines_and_eval.py` + `coupled_franka_plant.py` | Analytical PD/inertia | `7-D` `q, dq, q_target` | Yes | Uncalibrated gain-spread wrapper | No | N/A |
| `coupled_effective` | `baselines_and_eval.py` + `coupled_franka_plant.py` | Analytical coupled plant | `7-D` `q, dq, q_target` | Yes | Uncalibrated gain-spread wrapper | No | N/A *(identical to `diagonal_effective` at defaults)* |
| `lagrangian_franka` | `baselines_and_eval.py` + `franka_rigid_body_dynamics.py` | Analytical rigid-body | `7-D` `q, dq, q_target` | Yes | None | No | N/A |
| Phase 3.4 `B1/B2/B3` | `Research-002/checkpoints/phase3_4/` | Neural (det / prob / 5-member ensemble) | `15-D` / `6-D` | Single-step | Yes (`B2`, `B3`, `B4` conformal) | Synthetic contact modes | **YES (32 `.pt`)** |
| P4-T3 MLP | `Research-002/experiments/compliance_estimation_p4_t3/` | Neural MLP | Force-history margin | No | Margin MAE | Yes (synthetic) | **YES (1 `.pt`)** |

## Duplication & Technical Debt Identified
- **Two parallel, untrained PyTorch world-model stacks** in `Research-003` (`FrankaHCTTWorldModel` `14-D` vs `Probe1PyTorchWorldModel` `34/37-D`).
- **Overlapping data adapters/schemas:** `probe1_world_model/dataset_adapter.py` (`probe1_world_model_dataset_v0.0.1`) vs `probe1_3d/probe1_data_adapter.py` vs `probe1_3d/trajectory_schema.py`.
- **`coupled_effective` defaults:** off-diagonal coupling and Coriolis default to `0.0`, duplicating `diagonal_effective` until calibrated.
- **No `predict.py` integration** for `FrankaHCTTWorldModel` (CLI currently serves analytical baselines only).
