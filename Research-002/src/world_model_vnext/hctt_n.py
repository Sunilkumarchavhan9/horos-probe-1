"""HOROS PROBE-1 — HCTT-N: Variable-Contact History-Conditioned World Model.

Advances PROBE-1 toward an integrated, action-conditioned physical world model
for variable multi-finger contact interfaces (N in {3, 4, 5}).

Architecture:
- Permutation-aware contact-token encoder (DeepSets + Self-Attention)
- Causal temporal transformer backbone with 1D Rotary Position Embeddings (RoPE)
- Dual active probing integration channels:
  * Path 1: Tangential micro-probing (friction, compliance, partial slip)
  * Path 2: Controlled micro-lift (mass, inertia, load sharing)
- Decoupled prediction heads producing all 12 specified world-model outputs:
  1. Future state residual trajectory (delta_state)
  2. Net 6-axis wrench trajectory (net_wrench)
  3. Per-contact force trajectories (contact_forces, shape B, H, N, 3) - Permutation equivariant
  4. Contact mode probabilities (contact_mode_probs, shape B, H, N, 5) - Permutation equivariant
  5. Time-to-slip estimate (time_to_slip, shape B, N) - Permutation equivariant
  6. Contact loss probability (contact_loss_prob, shape B, N) - Permutation equivariant
  7. Dynamic mass estimate and uncertainty (dynamic_mass, shape B, 2) - Permutation invariant
  8. Friction coefficient estimates and uncertainty (friction_estimates, shape B, N, 2) - Permutation equivariant
  9. Dynamic compliance estimates (compliance_estimates, shape B, N) - Permutation equivariant
  10. Grasp stability margin (stability_margin, shape B, 1) - Permutation invariant
  11. Recovery action feasibility vector (recovery_feasibility, shape B, 4) - Permutation invariant
  12. Epistemic trust / confidence score (trust_score, shape B, 1) - Permutation invariant

Strict Non-Privileged Guarantee:
Inputs must never contain ground-truth friction, true mass, or future state information.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .contact_encoder import PermutationAwareContactEncoder
from .contact_tokens import (
    CONTACT_TOKEN_DIM,
    MAX_SUPPORTED_CONTACTS,
    assert_no_privileged_contact_data,
)
from .contracts import (
    ContractViolationError,
    assert_no_privileged_keys_in_inputs,
)
from .hctt import HCTTDecoderLayer, RotaryPositionEmbedding
from .runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED


@dataclass
class HCTTNConfig:
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 6
    history_horizon: int = 10
    max_future_horizon: int = 20
    max_contacts: int = MAX_SUPPORTED_CONTACTS
    contact_token_dim: int = CONTACT_TOKEN_DIM
    state_dim: int = 23
    action_dim: int = 12
    dropout: float = 0.0


class HCTTNWorldModel(nn.Module):
    """HCTT-N Variable-Contact History-Conditioned World Model."""

    def __init__(self, config: Optional[HCTTNConfig] = None):
        super().__init__()
        self.config = config or HCTTNConfig()
        D = self.config.d_model
        H = self.config.num_heads
        if D % H != 0:
            raise ContractViolationError(f"d_model ({D}) must be divisible by num_heads ({H})")
        d_head = D // H

        # Strict governance invariant checks on instantiation
        if TRAINING_PERMITTED != 0:
            raise ContractViolationError("Governance violation: TRAINING_PERMITTED != 0")
        if EXECUTION_AUTHORIZED != 0:
            raise ContractViolationError("Governance violation: EXECUTION_AUTHORIZED != 0")

        # 1. Permutation-Aware Contact Token Encoder (supports 21D v1.1.0 and 18D v1.0.0)
        self.contact_encoder = PermutationAwareContactEncoder(
            token_dim=self.config.contact_token_dim,
            d_model=D // 2,
            num_layers=2,
            num_heads=4,
            dropout=self.config.dropout,
        )

        # 2. Input Projections
        self.state_proj = nn.Linear(self.config.state_dim, D // 4)
        self.action_proj = nn.Linear(self.config.action_dim, D // 4)
        self.future_action_proj = nn.Linear(self.config.action_dim, D)
        self.fusion_proj = nn.Linear((D // 2) + (D // 4) + (D // 4), D)

        # Active probing pathways input projections & fusion layers
        # Path 1 (tangential): [mu, sigma_mu, kc, slip_ratio, stability_margin]
        self.path1_proj = nn.Linear(5, D // 4)
        self.contact_path1_fusion = nn.Sequential(
            nn.Linear((D // 2) + (D // 4), D // 2),
            nn.LayerNorm(D // 2),
            nn.GELU(),
        )
        # Path 2 (micro-lift): [mass, sigma_m, Ixx, Iyy, Izz]
        self.path2_proj = nn.Linear(5, D // 4)
        self.global_path2_fusion = nn.Sequential(
            nn.Linear(D + (D // 4), D),
            nn.LayerNorm(D),
            nn.GELU(),
        )
        self.future_path2_fusion = nn.Sequential(
            nn.Linear(D + (D // 4), D),
            nn.LayerNorm(D),
            nn.GELU(),
        )

        # Explicit conservative fallback defaults when active probing features are unavailable (None)
        # Path 1 prior: [mu=0.5, sigma_mu=0.5 (unprobed high uncertainty), kc=2.5 N/mm, slip_ratio=0.0, margin=1.0]
        self.register_buffer(
            "default_path1_prior",
            torch.tensor([0.5, 0.5, 2.5, 0.0, 1.0], dtype=torch.float32),
            persistent=False,
        )
        # Path 2 prior: [mass=0.5 kg, sigma_m=0.5 kg (unprobed high uncertainty), Ixx=0.0025, Iyy=0.0025, Izz=0.0025]
        self.register_buffer(
            "default_path2_prior",
            torch.tensor([0.5, 0.5, 0.0025, 0.0025, 0.0025], dtype=torch.float32),
            persistent=False,
        )

        # 3. Temporal Rotary Position Embedding & Causal RoPE Decoder Backbone
        max_len = max(64, self.config.history_horizon + self.config.max_future_horizon + 8)
        self.rope = RotaryPositionEmbedding(head_dim=d_head, max_seq_len=max_len)
        self.layers = nn.ModuleList([
            HCTTDecoderLayer(
                d_model=D,
                num_heads=H,
                d_head=d_head,
                ffn_mult=4,
                dropout=self.config.dropout,
                rope=self.rope,
            )
            for _ in range(self.config.num_layers)
        ])
        self.final_norm = nn.LayerNorm(D)

        # ==============================================================================
        # 12 World-Model Prediction Heads
        # ==============================================================================

        # Head 1: Future state residual trajectory (delta_state, shape B, H_fut, state_dim)
        self.head_delta_state = nn.Sequential(
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, self.config.state_dim),
        )

        # Head 2: Net 6-axis wrench trajectory (net_wrench, shape B, H_fut, 6)
        self.head_net_wrench = nn.Sequential(
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, 6),
        )

        # Head 3: Per-contact force trajectories (contact_forces, shape B, H_fut, N, 3) - Equivariant
        self.head_contact_forces = nn.Sequential(
            nn.Linear(D + (D // 2), D),
            nn.GELU(),
            nn.Linear(D, 3),
        )

        # Head 4: Contact mode probabilities (contact_mode_probs, shape B, H_fut, N, 5) - Equivariant
        self.head_contact_mode_probs = nn.Sequential(
            nn.Linear(D + (D // 2), D),
            nn.GELU(),
            nn.Linear(D, 5),
        )

        # Head 5: Time-to-slip estimate (time_to_slip, shape B, N) - Equivariant
        self.head_time_to_slip = nn.Sequential(
            nn.Linear(D + (D // 2), D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 1),
            nn.Softplus(),
        )

        # Head 6: Contact loss probability (contact_loss_prob, shape B, N) - Equivariant
        self.head_contact_loss_prob = nn.Sequential(
            nn.Linear(D + (D // 2), D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 1),
            nn.Sigmoid(),
        )

        # Head 7: Dynamic mass estimate & uncertainty (dynamic_mass, shape B, 2) - Invariant
        self.head_dynamic_mass = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 2),  # [mass, sigma_m]
        )

        # Head 8: Friction estimates & uncertainty (friction_estimates, shape B, N, 2) - Equivariant
        self.head_friction_estimates = nn.Sequential(
            nn.Linear(D + (D // 2), D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 2),  # [mu, sigma_mu]
        )

        # Head 9: Dynamic compliance estimates (compliance_estimates, shape B, N) - Equivariant
        self.head_compliance_estimates = nn.Sequential(
            nn.Linear(D + (D // 2), D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 1),
            nn.Softplus(),
        )

        # Head 10: Grasp stability margin (stability_margin, shape B, 1) - Invariant
        self.head_stability_margin = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 1),
            nn.Sigmoid(),
        )

        # Head 11: Recovery action feasibility vector (recovery_feasibility, shape B, 4) - Invariant
        self.head_recovery_feasibility = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 4),  # [preload_boost, reorient, micro_lift, abort]
            nn.Sigmoid(),
        )

        # Head 12: Epistemic trust / confidence score (trust_score, shape B, 1) - Invariant
        self.head_trust_score = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 1),
            nn.Sigmoid(),
        )

    def encode_temporal_backbone(
        self,
        hist_states: torch.Tensor,
        hist_actions: torch.Tensor,
        hist_contact_tokens: torch.Tensor,
        contact_mask: torch.Tensor,
        future_actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encodes history and future action tokens through the causal RoPE decoder."""
        B, T_hist, _ = hist_states.shape
        H_fut = future_actions.shape[1]
        N_max = hist_contact_tokens.shape[2]

        if contact_mask.ndim == 2:
            contact_mask_3d = contact_mask.unsqueeze(1).expand(B, T_hist, N_max)
        else:
            contact_mask_3d = contact_mask

        # 1. Permutation-aware contact token encoding
        per_contact_tokens, pooled_contact = self.contact_encoder(
            hist_contact_tokens,
            contact_mask_3d,
        )

        # 2. Fuse state, action, and pooled contact representations
        s_emb = self.state_proj(hist_states)
        a_emb = self.action_proj(hist_actions)
        hist_fused = torch.cat([pooled_contact, s_emb, a_emb], dim=-1)
        hist_tokens = self.fusion_proj(hist_fused)

        # 3. Project future action tokens
        future_tokens = self.future_action_proj(future_actions)

        # 4. Concatenate sequence: [History Tokens (T_hist), Future Action Tokens (H_fut)]
        seq_tokens = torch.cat([hist_tokens, future_tokens], dim=1)
        seq_len = seq_tokens.shape[1]

        # 5. Strictly lower-triangular causal attention mask (B, L, L) where True = allowed to attend
        causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=seq_tokens.device))
        causal_mask = causal.unsqueeze(0).expand(B, -1, -1)

        # 6. Causal RoPE Transformer Decoder pass (rotates Q and K at every layer via self.rope)
        x = seq_tokens
        for layer in self.layers:
            x = layer(x, causal_mask)
        encoded_seq = self.final_norm(x)

        encoded_hist = encoded_seq[:, :T_hist]
        encoded_future = encoded_seq[:, T_hist:]
        return encoded_hist, encoded_future, per_contact_tokens

    def forward(
        self,
        hist_states: torch.Tensor,              # (B, T_hist, state_dim)
        hist_actions: torch.Tensor,             # (B, T_hist, action_dim)
        hist_contact_tokens: torch.Tensor,      # (B, T_hist, N_max, 18 or 21)
        contact_mask: torch.Tensor,             # (B, N_max) or (B, T_hist, N_max) bool
        future_actions: torch.Tensor,           # (B, H_fut, action_dim)
        probing_path1_features: Optional[torch.Tensor] = None, # (B, N_max, 5)
        probing_path2_features: Optional[torch.Tensor] = None, # (B, 5)
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward prediction pass across all 12 physical world model heads."""
        if metadata is not None:
            assert_no_privileged_keys_in_inputs(metadata)
            assert_no_privileged_contact_data(metadata)

        B, _, _ = hist_states.shape
        H_fut = future_actions.shape[1]
        N_max = hist_contact_tokens.shape[2]

        # Resolve active contact mask at latest observation step t
        if contact_mask.ndim == 2:
            c_mask = contact_mask.bool()
        else:
            c_mask = contact_mask[:, -1].bool()

        encoded_hist, encoded_future, per_contact_tokens = self.encode_temporal_backbone(
            hist_states=hist_states,
            hist_actions=hist_actions,
            hist_contact_tokens=hist_contact_tokens,
            contact_mask=contact_mask,
            future_actions=future_actions,
        )

        # Probing Path 1 (tangential): connect into per-contact equivariant pathway (with fallback default)
        if probing_path1_features is None:
            path1_in = self.default_path1_prior.to(
                device=hist_states.device, dtype=hist_states.dtype
            ).view(1, 1, 5).expand(B, N_max, 5)
        else:
            if probing_path1_features.shape != (B, N_max, 5):
                raise ContractViolationError(
                    f"probing_path1_features must have shape ({B}, {N_max}, 5), got {tuple(probing_path1_features.shape)}"
                )
            path1_in = probing_path1_features

        path1_emb = self.path1_proj(path1_in) * c_mask.unsqueeze(-1).float()
        anchor_contact_equivariant = self.contact_path1_fusion(
            torch.cat([per_contact_tokens[:, -1], path1_emb], dim=-1)
        ) * c_mask.unsqueeze(-1).float()

        # Probing Path 2 (micro-lift): connect into global history & future pathways (with fallback default)
        if probing_path2_features is None:
            path2_in = self.default_path2_prior.to(
                device=hist_states.device, dtype=hist_states.dtype
            ).view(1, 5).expand(B, 5)
        else:
            if probing_path2_features.shape != (B, 5):
                raise ContractViolationError(
                    f"probing_path2_features must have shape ({B}, 5), got {tuple(probing_path2_features.shape)}"
                )
            path2_in = probing_path2_features

        path2_emb = self.path2_proj(path2_in)  # (B, D//4)
        anchor_repr = self.global_path2_fusion(
            torch.cat([encoded_hist[:, -1], path2_emb], dim=-1)
        )
        encoded_future_global = self.future_path2_fusion(
            torch.cat([encoded_future, path2_emb.unsqueeze(1).expand(-1, H_fut, -1)], dim=-1)
        )

        # Joint representations for per-contact heads
        anchor_expanded = anchor_repr.unsqueeze(1).expand(-1, N_max, -1)
        contact_joint = torch.cat([anchor_expanded, anchor_contact_equivariant], dim=-1)

        future_expanded = encoded_future_global.unsqueeze(2).expand(-1, -1, N_max, -1)
        contact_hist_broad = anchor_contact_equivariant.unsqueeze(1).expand(-1, H_fut, -1, -1)
        contact_temporal_joint = torch.cat([future_expanded, contact_hist_broad], dim=-1)

        # ==============================================================================
        # Evaluate 12 World-Model Prediction Heads
        # ==============================================================================

        # Head 1: delta_state (B, H_fut, state_dim)
        pred_delta_state = self.head_delta_state(encoded_future_global)

        # Head 2: net_wrench (B, H_fut, 6)
        pred_net_wrench = self.head_net_wrench(encoded_future_global)

        # Head 3: contact_forces (B, H_fut, N_max, 3) - Equivariant
        pred_contact_forces = self.head_contact_forces(contact_temporal_joint)

        # Head 4: contact_mode_probs (B, H_fut, N_max, 5) - Equivariant
        pred_contact_mode_probs = F.softmax(self.head_contact_mode_probs(contact_temporal_joint), dim=-1)

        # Head 5: time_to_slip (B, N_max) - Equivariant
        pred_time_to_slip = self.head_time_to_slip(contact_joint).squeeze(-1)

        # Head 6: contact_loss_prob (B, N_max) - Equivariant
        pred_contact_loss_prob = self.head_contact_loss_prob(contact_joint).squeeze(-1)

        # Head 7: dynamic_mass (B, 2) [mass, sigma_m] - Invariant
        pred_dynamic_mass = self.head_dynamic_mass(anchor_repr)

        # Head 8: friction_estimates (B, N_max, 2) [mu, sigma_mu] - Equivariant
        pred_friction_estimates = self.head_friction_estimates(contact_joint)

        # Head 9: compliance_estimates (B, N_max) - Equivariant
        pred_compliance_estimates = self.head_compliance_estimates(contact_joint).squeeze(-1)

        # Head 10: stability_margin (B, 1) - Invariant
        pred_stability_margin = self.head_stability_margin(anchor_repr)

        # Head 11: recovery_feasibility (B, 4) - Invariant
        pred_recovery_feasibility = self.head_recovery_feasibility(anchor_repr)

        # Head 12: trust_score (B, 1) - Invariant
        pred_trust_score = self.head_trust_score(anchor_repr)

        # Zero out inactive contacts in per-contact predictions
        pred_contact_forces = pred_contact_forces * c_mask.unsqueeze(1).unsqueeze(-1).float()
        pred_contact_mode_probs = pred_contact_mode_probs * c_mask.unsqueeze(1).unsqueeze(-1).float()
        pred_time_to_slip = pred_time_to_slip * c_mask.float()
        pred_contact_loss_prob = pred_contact_loss_prob * c_mask.float()
        pred_friction_estimates = pred_friction_estimates * c_mask.unsqueeze(-1).float()
        pred_compliance_estimates = pred_compliance_estimates * c_mask.float()

        return {
            "delta_state": pred_delta_state,
            "net_wrench": pred_net_wrench,
            "contact_forces": pred_contact_forces,
            "contact_mode_probs": pred_contact_mode_probs,
            "time_to_slip": pred_time_to_slip,
            "contact_loss_prob": pred_contact_loss_prob,
            "dynamic_mass": pred_dynamic_mass,
            "friction_estimates": pred_friction_estimates,
            "compliance_estimates": pred_compliance_estimates,
            "stability_margin": pred_stability_margin,
            "recovery_feasibility": pred_recovery_feasibility,
            "trust_score": pred_trust_score,
        }
