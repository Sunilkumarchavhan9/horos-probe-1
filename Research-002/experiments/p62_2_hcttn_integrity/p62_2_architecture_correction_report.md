# HOROS PROBE-1 — P62.2 Architecture Correction Report

## 1. Temporal Causal RoPE Backbone (`hctt_n.py`)

In P62.1, `HCTTNWorldModel` instantiated `self.rope = RotaryPositionEmbedding(head_dim=d_head, max_seq_len=64)` but delegated sequence encoding to `torch.nn.TransformerEncoder`, which uses standard unrotated multi-head attention and silently left `self.rope` unused.

In P62.2, the backbone is replaced with a stack of `HCTTDecoderLayer` blocks (`Research-002/src/world_model_vnext/hctt.py`), each containing:
- Pre-LayerNorm (`norm1`, `norm2`)
- `CausalRoPESelfAttention` sharing `self.rope` across all layers
- 4x GELU feed-forward network (`ffn`)
- Final `LayerNorm` (`self.final_norm`)

The concatenated sequence $S = [h_1, \dots, h_{T_{\text{hist}}}, f_1, \dots, f_{H_{\text{fut}}}]$ of length $L = T_{\text{hist}} + H_{\text{fut}}$ is masked by a strict lower-triangular boolean matrix $M \in \{\text{True}, \text{False}\}^{B \times L \times L}$ (`torch.tril(torch.ones(L, L, dtype=torch.bool))`), guaranteeing:
1. History token $i < T_{\text{hist}}$ attends strictly to keys $j \le i$ (never future history steps or proposed future actions).
2. Future token $T_{\text{hist}} + h$ attends strictly to history $0 \dots T_{\text{hist}} - 1$ and past/current future actions $0 \dots h$.
3. Query-key inner products at every layer incorporate relative temporal offsets via orthogonal rotary transformations $(q_{\text{rot}}, k_{\text{rot}}) = \text{RoPE}(q, k)$.

## 2. Dual Active Probing Pathway Integration

Both probing projections (`self.path1_proj` and `self.path2_proj`) are now wired directly into `HCTTNWorldModel.forward()`:

- **Path 1 (Tangential Micro-Probing, `(B, N_max, 5)`):**
  - Features: $[\hat{\mu}_i, \sigma_{\mu, i}, \hat{k}_{ci}, \text{slip\_ratio}_i, \text{margin}_i]$.
  - Missing-feature fallback default (`default_path1_prior`): `[0.5, 0.5, 2.5, 0.0, 1.0]`.
  - Masked by `c_mask` (`(B, N_max)`) so inactive fingers remain strictly zero.
  - Fused pointwise per contact via `self.contact_path1_fusion` into `anchor_contact_equivariant`, directly modulating all 6 per-contact heads (`contact_forces`, `contact_mode_probs`, `time_to_slip`, `contact_loss_prob`, `friction_estimates`, `compliance_estimates`) while preserving strict permutation equivariance.

- **Path 2 (Controlled Micro-Lift, `(B, 5)`):**
  - Features: $[\hat{m}, \sigma_m, I_{xx}, I_{yy}, I_{zz}]$.
  - Missing-feature fallback default (`default_path2_prior`): `[0.5, 0.5, 0.0025, 0.0025, 0.0025]`.
  - Fused into both the anchor representation (`self.global_path2_fusion`) and future temporal states (`self.future_path2_fusion`), modulating global and trajectory heads (`dynamic_mass`, `stability_margin`, `recovery_feasibility`, `trust_score`, `delta_state`, `net_wrench`) without breaking future-action causality or contact permutation invariance.

## 3. Schema v1.1.0 Contact Geometry & Encoder Compatibility

- `contact_tokens.py` introduces `SCHEMA_VERSION = "1.1.0"` with `CONTACT_TOKEN_DIM = 21` (`CONTACT_TOKEN_DIM_V2 = 21`), appending 3D object-relative contact position $(x, y, z)$ in millimeters at indices `[18:21]`.
- Legacy Schema `v1.0.0` (`CONTACT_TOKEN_DIM_V1 = 18`) remains supported via `to_vector(schema_version="1.0.0")`, `ContactToken.from_vector(...)`, `ContactFrame(schema_version="1.0.0")`, and automatic zero-padding in `PermutationAwareContactEncoder._align_token_dim()`.
- `ContactSetAttentionBlock` includes an all-padded row safeguard so dynamic contact loss (0 active contacts at a step) executes without softmax `NaN`.
