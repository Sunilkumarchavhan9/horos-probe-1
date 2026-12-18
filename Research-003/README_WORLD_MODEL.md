# HOROS PROBE-1 — World Model Training & Evaluation Guide

## Prerequisites
- Python 3.11+ with PyTorch, NumPy, and `h5py` installed.
- Set `PYTHONPATH=Research-003/src`.
- A validated EXP-001 HDF5 dataset directory containing `episodes/*.h5` and `collection_manifest.json`.

## 1. Validate Dataset (Offline, $0.00)
```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/validate_probe1_dataset.py --dataset-dir <PATH_TO_EPISODES_DIR>
```

## 2. Training Preflight & Dry-Run ($0.00)
```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/modal_train_app.py --dataset-subpath datasets/probe1_exp01 --output-subpath training_runs/probe1_exp01
```
Defaults to `DRY_RUN_ONLY` (zero GPU provisioning, zero Modal spend).

## 3. Local Training (CPU / Local GPU)
Use `run_local_training_from_hdf5()` in `Research-003/scripts/modal_train_app.py` with `Research-003/configs/probe1_exp001_baseline.json`.

## 4. Evaluate Checkpoint Against Baselines
```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/evaluate_probe1_world_model.py `
  --dataset-dir <PATH_TO_EPISODES_DIR> `
  --checkpoint <PATH_TO_BEST_CKPT.pt> `
  --output evaluation_report.json
```
Evaluates `persistence`, `simple_linear`, and `probe1_world_model` across separate `train`, `validation`, and `test` splits.

## 5. Run Unit Tests
```powershell
python -m pytest Research-003/tests -q
```
