# HOROS PROBE-1 — Phase 1.5 HCTT-256 Architecture Audit

- **Source:** `Research-002/src/world_model_vnext/hctt.py` & `contracts.py`
- **Architecture:** 6 Pre-LN RoPE Transformer decoder layers, `d_model=256`, `num_heads=8`, `d_head=32`, `ffn_mult=4`, `H_hist=10`, `H ∈ {1, 3, 5, 10, 20}`.
- **Action-Conditioned?** **YES (by architecture):** `future_actions (B, H_fut, action_dim)` are embedded via `self.future_action_in_proj[task]` + `future_horizon_embedding` + `task_emb` + `token_type_embedding(1)`, concatenated after history tokens, and decoded with `build_causal_history_future_mask(hist_mask, future_action_mask)`.
- **Uncertainty Output:** Heteroscedastic **aleatoric** log-variance (`pred_state_logvar`, `pred_wrench_logvar`, clamped `[-10, 6]`), plus `pred_uncertainty_total` and sigmoid `pred_epistemic_trust_score` (uncalibrated score, **not** conformal or ensemble epistemic uncertainty).
- **Training Authorization:** Hard-locked in `runner.py` (`TRAINING_PERMITTED = 0`, `EXECUTION_AUTHORIZED = 0`); `scoped_training_auth_v2.py` enforces `PENDING_HUMAN_APPROVAL` and single-use SHA-256-checked authorization JSON.
- **Schema Compatibility Gap:** HCTT-256 `peg_in_hole` expects `state_dim=15` (`pos, vel, rot, wrench`), `action_dim=6`, `wrench_dim=6`, `len=30`. Recovered Smoke-22/24/26 episodes have `7`-DoF joint state/target (`q, dq, q_target`), `len=400`, and no 6-axis wrench (`wrench_6d: UNAVAILABLE`). A checkpoint trained on the 15-D/6-D schema is **not directly compatible** with 7-DoF Smoke episodes without schema adaptation and authorized retraining.
