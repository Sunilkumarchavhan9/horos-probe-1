# HOROS PROBE-1 — Baseline & Ablation Plan

**Prerequisites:** Brev Operation A (`phase03g-brev-qual-01` 11/11 PASS) -> Operation B (`phase043_smoke_collection`) -> Operation C (`phase043_pilot_collection`).

---

## 1. Planned Baselines & Ablations
1. **B0:** `PersistenceZeroDeltaBaseline` (zero-parameter lower bound).
2. **B1:** `Probe1PyTorchWorldModel(architecture="residual_mlp")` (non-recurrent window).
3. **B2:** `Probe1PyTorchWorldModel(architecture="gru")` (primary causal temporal baseline).
4. **B3:** `Probe1PyTorchWorldModel(architecture="transformer")` (attention scaling baseline).
5. **Ablation A1 (Context Conditioning):** `context_dim=8` (`PhysicalContextSpec`) vs. `context_dim=0` (non-privileged blind generalization).
6. **Ablation A2 (Uncertainty Objective):** Gaussian NLL vs. pure MSE (impact on calibration & ECE).
7. **Ablation A3 (History Window `k`):** `k ∈ {1, 5, 10, 20}` on contact-transition accuracy.

## 2. Experiment Manifest Template (`Probe1ModelConfig` + `save_checkpoint`)
Every trained run must persist:
- `config.to_dict()` and `config_sha256`
- `checkpoint_sha256` and `model_schema_version` (`probe1_world_model_v0.1`)
- Dataset split manifest SHA-256 (`40/10/10` configuration IDs)
- Held-out test metrics JSON (never training loss alone)
