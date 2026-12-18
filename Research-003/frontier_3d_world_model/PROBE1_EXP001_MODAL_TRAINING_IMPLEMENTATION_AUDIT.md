# PROBE-1 EXP-001 — Modal Training Implementation Audit

**Inspected File:** `Research-003/scripts/modal_train_app.py`  
**Frozen Model Config:** `Probe1ModelConfig()` in `Research-003/src/probe1_3d/probe1_pytorch_world_model.py` (`architecture="gru"`, `history_len=10`, `horizon=10`, `hidden_dim=128`, `num_layers=2`, `seed=3402026`, `config_sha256="b07b931b2d9a41891741a64dcb02d65b9ab741dd0cf44dec41c27add42628468"`).

---

## 1. Current State

- `run_local_training_from_hdf5()` is complete and preserved: it loads `*.h5`, splits via `split_episodes_by_config()`, builds causal windows `(history_len=10, horizon=10)` via `build_causal_training_windows()`, and calls `train_probe1_world_model()`.
- `main()` in `modal_train_app.py` currently supports `--execute`, validates `HumanApprovalGate`, and returns `BLOCKED_NO_VALIDATED_SIMULATOR_DATASET` (exit code `1`) instead of dispatching a Modal GPU training job.

---

## 2. Exact Work Required for Remote Modal Training

1. **Modal Image & App Definition:** Define a lightweight PyTorch/CUDA Modal image (no Isaac Sim required; `torch==2.7.0`, `numpy==1.26.4`, `h5py==3.12.1`) mounting `horos-probe1-sim-outputs` at `/vol/sim_outputs` and local `Research-003`.
2. **Pre-Dispatch Fail-Closed Dataset Gates:** Before `Function.spawn()`, require:
   - Structural validation (`validate_dataset_directory(..., require_manifest=True)`) passing.
   - Scientific qualification (`evaluate_scientific_dataset_qualification(..., history_len=10, horizon=10)`) confirming `usable_causal_windows.train > 0`, `usable_causal_windows.val > 0`, disjoint `train`/`val`/`test` configs, and single consistent `action_representation`.
3. **Remote Execution & Cancellation:** Dispatch via `Function.spawn()` with `FunctionCall.get(timeout=...)` and `cancel(terminate_containers=True)` on deadline expiry, calling `run_local_training_from_hdf5()` inside the remote container and committing checkpoints + training manifest + `config_sha256` to `horos-probe1-sim-outputs`.
4. **Frozen Baseline Preservation:** Keep `Probe1ModelConfig` and `run_local_training_from_hdf5()` unchanged.
