# HOROS PROBE-1 — Model Release & Deployment Strategy

**Inference Contract:** `Research-003/src/probe1_3d/probe1_pytorch_world_model.py` (`INFERENCE_CONTRACT_VERSION = "probe1_infer_v1"`)

---

## 1. Versioned Inference Contract
- **Request (`Probe1InferenceRequest`):** Validates `contract_version == "probe1_infer_v1"`, `model_version`, finite `obs_history: (B, k, obs_dim)`, finite `actions: (B, H, action_dim)`, optional `context: (B, context_dim)`, and causal timestamps (batch and single-step `B=1` supported uniformly).
- **Response (`Probe1InferenceResponse`):** Returns `predicted_states`, strictly positive `state_uncertainty_std`, `predicted_mode_logits`, `model_version`, and explicit `availability` flags.

## 2. Distribution & SDK Roadmap (Future — Post-Benchmark Validation)
1. **Open Research & Weights:** Release Apache-2.0 code + SHA-256 verified checkpoints on Hugging Face / GitHub Releases **only after** real simulation benchmark validation passes.
2. **Python SDK:** Thin wrapper around `Probe1InferenceRequest` / `Probe1InferenceResponse` + TorchScript/ONNX export.
3. **C++ SDK (100 Hz Real-Time Control):** LibTorch / ONNX Runtime C++ bindings sharing the exact `probe1_infer_v1` tensor schema.
4. **Hosted API & Enterprise Self-Hosted:** Containerized gRPC/HTTP inference service (deferred; no production server built in this phase).
5. **Compute Allocation:** Brev (`$1,000` credits) for approved Isaac Sim data generation; Modal (`$5,000` credits) for approved PyTorch training & evaluation.
