# HOROS PROBE-1 — P63.3 Repository State Audit

**Branch:** `research/probe1-p633-dataset-qualification`  
**Base (`origin/main`):** `c5a6af37bda4c04bbb1e2e98ff5f73a015f25e93`  
**Governance State:** `TRAINING_PERMITTED = 0` | `EXECUTION_AUTHORIZED = 0` | `NEW_HOLDOUT_GENERATION = NOT_AUTHORIZED` | `FINAL_HOLDOUT_EVALUATION = BLOCKED`

---

## 1. Classification Legend

- **Verified Fact:** Directly observed in source code, manifests, checkpoints, or test output on `main` (`c5a6af3`).
- **Epistemic Boundary:** Synthetic unit-test passes verify software contracts and tensor math only; they do **not** establish physical prediction accuracy.

---

## 2. Precise Component Inventory

| Category | Component & Repository Path | Status | Evidence & Notes |
|---|---|---|---|
| **1. Fully Implemented (Untrained)** | **HCTT-256 Backbone & Pipeline:** `Research-002/src/world_model_vnext/hctt.py`, `dataset.py`, `target_loader.py`, `losses.py`, `splits.py`, `evaluator.py`, `runner.py` | **Implemented & Software-Tested (Untrained)** | Locked 6-layer, 256-dim, 8-head causal RoPE Transformer for `compliant_prelift` (23D/5D) & `peg_in_hole` (15D/6D). `TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`. Zero HCTT-256 checkpoints exist on disk. |
| **1. Fully Implemented (Untrained)** | **HCTT-N Variable-Contact Model:** `Research-002/src/world_model_vnext/hctt_n.py`, `contact_tokens.py`, `contact_encoder.py`, `multi_rate_adapter.py`, `active_probing.py` | **Implemented & Software-Tested (Untrained)** | 12-head variable-contact (`N in {3,4,5}`) model with 21D `ContactToken` v1.1.0, permutation invariance/equivariance (`< 1e-5`), causal `MultiRateTemporalAdapter` (1000->200->100 Hz), and P62.3/P62.3.1/P62.3.2 identifiability estimators. Zero HCTT-N checkpoints exist on disk. |
| **1. Fully Implemented (Untrained)** | **HCTT-N Read-Only Evaluation & Data Pipeline:** `Research-002/src/world_model_vnext/hctt_n_evaluator.py`, `hcttn_dataset.py`, `hcttn_target_loader.py`, `hcttn_benchmark.py` | **Implemented & Software-Tested** | Hardened in P63.1.1 & P63.2.1: evaluates all 12 heads (`inertia` explicitly `UNSUPPORTED`), enforces `strict_unpadded` history, checkpoint weight binding, full-batch sufficient statistics, and nested redaction. |
| **1. Fully Implemented (Certified Software/Bench)** | **Quarantine, Custody & Isolation Infrastructure:** `contracts.py`, `evaluation_lock.py`, `ed25519_manifest.py`, `ipc_filter.py`, `worker_isolation.py`, `runtime_isolation.py`, `security_attestation.py` | **Implemented & Software-Tested** | Stage 3.5 `final_holdout/` (120 episodes) quarantined (`COMPROMISED_PUBLIC_EXPOSURE`, SHA-256 anchored in `contracts.py`). |
| **1. Fully Implemented (Trained Frozen Baselines)** | **Phase 3.4 Frozen Baselines (`B1`–`B4`):** `Research-002/checkpoints/phase3_4/` (37 files) & `Research-002/experiments/compliance_estimation_p4_t3/checkpoints/best_p4_t3_mlp.pt` | **Trained & Frozen** | Single-step Markovian MLPs (`B1` Det, `B2` Prob, `B3` 5-member Ensemble, `B4` Conformal) for legacy 15D/6D and 23D/5D tasks. Incompatible with 12D/21D HCTT-N schema. |
| **2. Partially Implemented** | **GR00T Teleop G1 Data Integration:** `datasets/groot_teleop_g1.py`, `reproducibility/manifests/groot_teleop_g1_manifest.json` | **Loader + Manifest Only (0 Local Episodes)** | PyTorch `Dataset` for 29-DoF joints, 26D actions, 3 RGB cameras (`224x224x3`). Zero `.h5` files exist in the workspace; no tactile/F-T channels exist in GR00T. |
| **2. Partially Implemented** | **Closed-Loop PLCEA & Simulators:** `Research-002/src/` pure-Python `CompliantPreLiftContactEnv`, `PegInHoleEnv`, `PLCEAActionSubstitutor` | **Pure-Python Sim Only** | Verified in software & CPU NumPy simulation + ATI Nano17 noise baseline (`Research-002/calibration/ati_nano17_10k_baseline.npz`). |
| **3. Exists Only as Specification** | **Multimodal RGB-D + Whole-Body Humanoid World Model:** `05-benchmark-design.md`, `Research-002/experiments/world_model_vnext/horos_world_model_vnext_spec.md` (Visual scope), `Research-002/experiments/stage37_blind_evaluation/` | **Spec Only** | No 3D/RGB-D scene encoder, no full-body locomotion/base-pose predictor, no Isaac Sim 5.1 / PhysX 5 / TacSL runtime, and no Unitree G1/H1 hardware in workspace. |
| **4. Tested Only with Synthetic Fixtures** | **HCTT-256, HCTT-N, Evaluator & Pipeline:** `Research-002/tests/test_p62_*.py`, `test_p63_*.py`, `test_p43_*.py` | **Synthetic Verification Only** | All P62/P63 tests use deterministic synthetic in-memory fixtures. Zero empirical accuracy claims can be made. |
| **5. Validated Using Real Hardware/Sensor Data** | **ATI Nano17 Bench Noise Baseline:** `Research-002/calibration/ati_nano17_10k_baseline.npz`, `Research-002/scripts/calibrate_ati_nano17.py` | **Real Sensor Noise Baseline Only** | 10,000-sample bench noise characterization (`sigma_n`, `sigma_t`, AR(1) `rho1`). Not a manipulation trajectory dataset. |
| **6. Blocked by Missing Data / Schemas** | **HCTT-N Training & Empirical Benchmarking:** `hcttn_dataset.py` vs. `stage3_production/` & `prelift_long/` | **Blocked (0 / 1,500 Compatible)** | P63.2.1 audit confirmed 1,500 existing Stage 3 / 3.5 episodes have 5D/6D actions, 0 `contact_tokens`, and global 1D `modes` only (`ACTION_SCHEMA_MISMATCH+MISSING_CONTACT_TOKENS`). |
| **7. Not Implemented At All** | **HCTT-N Inertia Prediction Head, 3D/RGB-D Scene Encoder, Whole-Body Base/Balance Dynamics, Variable-Contact Sim Data Generator (12D/21D), Trained HCTT-256 / HCTT-N Weights** | **Not Implemented** | `HCTTNReadOnlyEvaluator` explicitly reports `inertia` as `UNSUPPORTED`. |
