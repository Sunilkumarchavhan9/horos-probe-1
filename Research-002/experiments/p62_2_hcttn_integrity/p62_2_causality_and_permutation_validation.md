# HOROS PROBE-1 — P62.2 Causality and Permutation Validation

## 1. Temporal Causality Guarantees

`HCTTNWorldModel` processes a unified sequence of length $L = T_{\text{hist}} + H_{\text{fut}}$:
- Indices $0 \dots T_{\text{hist}} - 1$: Fused history representations (`[pooled_contact, state_emb, action_emb]`).
- Indices $T_{\text{hist}} \dots T_{\text{hist}} + H_{\text{fut}} - 1$: Proposed future actions (`future_action_proj(future_actions)`).

With the causal lower-triangular mask $M_{q,k} = \mathbf{1}[k \le q]$ enforced inside every `CausalRoPESelfAttention` layer:
1. **History Causality:** Mutating `hist_states[:, t_mut:]`, `hist_actions[:, t_mut:]`, or `hist_contact_tokens[:, t_mut:]` leaves `encoded_hist[:, :t_mut]` numerically identical (`atol = 1e-6`).
2. **Future Action Causality:** Mutating `future_actions[:, h_mut:]` leaves:
   - All trajectory predictions at earlier horizons (`delta_state[:, :h_mut]`, `net_wrench[:, :h_mut]`, `contact_forces[:, :h_mut]`, `contact_mode_probs[:, :h_mut]`) invariant (`atol = 1e-6`).
   - All anchor-step heads (`dynamic_mass`, `stability_margin`, `recovery_feasibility`, `trust_score`, `time_to_slip`, `contact_loss_prob`, `friction_estimates`, `compliance_estimates`) invariant (`atol = 1e-6`).
3. **Non-Trivial Conditioning:** Mutating `future_actions[:, h_mut:]` strictly alters `delta_state[:, h_mut:]` and `net_wrench[:, h_mut:]`, confirming causal sensitivity without anti-causal leakage.
4. **Probing Channel Causality:** Path 1 and Path 2 probing features are extracted solely from observations $\tau \le t$ and injected downstream of the temporal backbone, preserving temporal causality.

## 2. Contact Permutation Invariance & Equivariance

Let $\pi$ be any permutation over contact slots $0 \dots N_{\max} - 1$ applied jointly to `hist_contact_tokens`, `contact_mask` (2D or 3D time-varying), and `probing_path1_features`:
- **Permutation-Equivariant Heads (6):**
  `contact_forces`, `contact_mode_probs`, `time_to_slip`, `contact_loss_prob`, `friction_estimates`, `compliance_estimates` permute identically by $\pi$ (`atol = 1e-5`) and remain strictly zero on inactive slots.
- **Permutation-Invariant Heads (6):**
  `delta_state`, `net_wrench`, `dynamic_mass`, `stability_margin`, `recovery_feasibility`, `trust_score` remain invariant under $\pi$ (`atol = 1e-5`), verified across variable active contact counts $N \in \{3, 4, 5\}$ and dynamic making/breaking sequences.
