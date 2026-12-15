# HOROS PROBE-1 — Model Validation Report

**Model Implementation:** `Research-003/src/probe1_3d/probe1_pytorch_world_model.py`  
**Compute Used:** CPU-only (`$0.00` GPU credits consumed).

---

## 1. Architectural Fixes & Validations Completed
1. **Base-State Residual Projection:** Replaced `obs_history[:, -1, :state_dim]` slicing with `self.base_state_proj = nn.Linear(obs_dim, state_dim, bias=False)` initialized to canonical identity on `[:min(obs_dim, state_dim)]`, preventing silent dimension-mismatch bugs when `obs_dim != state_dim`.
2. **Explicit Shape Validation:** Added `_validate_inputs()` checking `(B, k, obs_dim)`, `residual_mlp` `history_len`, `(B, H, action_dim)`, and `(B, context_dim)`.
3. **All 3 Architectures Validated on CPU (`residual_mlp`, `gru`, `transformer`):** Finite forward outputs, strictly positive `state_uncertainty_std`, finite backward gradients, deterministic seeded initialization, SHA-256 checkpoint save/load round-trips, `WorldModelProtocol` compatibility, and multi-horizon evaluation (`H = 1, 3, 5, 10, 20`).

*(Note: All validations used synthetic CPU unit-test fixtures for software verification; no real physical trajectory performance is claimed.)*
