# PROBE-1-EXP-001 — Research Execution Readiness Report

**Status:** `READY_FOR_REAL_DATA` (blocked only on live EXP-001 HDF5 trajectory collection; `$0.00` spent here).

## 1. Frozen Baseline Identity
- **Git commit:** `f01269f` (`research/probe1-exp001-smoke04-remediation`)
- **Model:** `Probe1PyTorchWorldModel` (`architecture="gru"`)
- **Config:** [probe1_exp001_baseline.json](file:///c:/projects/horos-probe-1/Research-003/configs/probe1_exp001_baseline.json)
- **Config SHA-256:** `e79ae15eb01c3c71c5a5e6895c3f45c046f09b8a65cf1c4ec3f88ff736cbdff0`
- **Parameter count:** `365,097`
- **Experiment Manifest:** [PROBE1_EXP001_EXPERIMENT_MANIFEST.json](file:///c:/projects/horos-probe-1/Research-003/configs/PROBE1_EXP001_EXPERIMENT_MANIFEST.json)

## 2. Controlled 12-Episode Pilot Design & Limitations
Defined by `build_physical_variation_matrix(mode="pilot")`:
- **3 masses** (`0.250`, `0.350`, `0.500` kg) $\times$ **2 frictions** (`(0.30, 0.25)`, `(0.50, 0.45)`) $\times$ **2 alignments** (`(0.0, 0.0)` nominal, `(0.004, 0.0)` misaligned) = **12 unique physical configs** (`8` train / `2` val / `2` held-out test).
- **Limitation:** 12 episodes (`1` seed/config) is a **pipeline feasibility pilot only** and is statistically insufficient for held-out generalization or failure-risk claims. Once verified, scale to `mode="full"` (`60` configs $\times$ `3..5` seeds = `180..300` episodes).

## 3. Exact Execution Commands (Run After Real HDF5 Data Exists)

### Step 1 — Dataset Acceptance Gate
```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/validate_probe1_dataset.py `
  --dataset-dir <PATH_TO_EXP001_EPISODES_DIR> `
  --expected-action joint_pos_target_rad `
  --require-manifest
```

### Step 2 — Pilot Training (Dry-Run First, Then Local/Authorized Modal)
```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/modal_train_app.py `
  --dataset-subpath datasets/probe1_exp01 `
  --output-subpath training_runs/probe1_exp01
```
*(To train locally on CPU/GPU once real `.h5` files are local, call `run_local_training_from_hdf5(dataset_dir=..., output_dir=..., model_cfg=..., train_cfg=...)`.)*

### Step 3 — Baseline Evaluation (Train / Val / Test Separate)
```powershell
$env:PYTHONPATH="Research-003/src"
python Research-003/scripts/evaluate_probe1_world_model.py `
  --dataset-dir <PATH_TO_EXP001_EPISODES_DIR> `
  --checkpoint <PATH_TO_TRAIN_OUT>/best.pt `
  --output <PATH_TO_TRAIN_OUT>/evaluation_report.json
```

### Step 4 — Held-Out Condition Evaluation
Inspect `splits.test.baselines.probe1_world_model.per_config_generalization` vs `splits.test.baselines.persistence` and `splits.test.baselines.simple_linear` inside `evaluation_report.json`.
