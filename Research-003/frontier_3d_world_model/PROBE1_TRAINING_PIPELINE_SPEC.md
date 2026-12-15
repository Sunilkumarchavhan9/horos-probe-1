# HOROS PROBE-1 — Training Pipeline Specification

**Implementation:** `Research-003/src/probe1_3d/probe1_training_pipeline.py`

---

## 1. Pipeline Stages
1. **HDF5 Loading:** `load_hdf5_episode_for_probe1()` loads `observables/*` and `privileged_targets/*` into `Probe1EpisodeData` with explicit `config_id`, `episode_id`, and `label_availability`.
2. **Configuration-Independent Split:** `split_episodes_by_config()` partitions by `config_id` (`40/10/10` ratios) and `_verify_disjoint_splits()` asserts zero `config_id` overlap across `train`, `val`, and `test`.
3. **Train-Only Normalization:** `TrainOnlyNormalizer.fit()` runs strictly on `train_ds` (`obs_history`, `actions`, `target_states`).
4. **Optimization:** `AdamW` + `CosineAnnealingLR` + `clip_grad_norm_` + validation-loss selection (`best.pt` and `last.pt`), supporting `--resume` via `load_checkpoint()`.
5. **Provenance:** Writes `training_manifest.json` containing `model_config`, `training_config`, `best_epoch`, `best_val_loss`, `best_checkpoint_sha256`, `last_checkpoint_sha256`, and `normalization_provenance: "train_split_only"`.
