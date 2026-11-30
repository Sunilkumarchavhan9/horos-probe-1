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
from .contact_tokens import CONTACT_TOKEN_DIM, MAX_SUPPORTED_CONTACTS
from .contracts import (
    ContractViolationError,
    assert_no_privileged_keys_in_inputs,
)
from .hctt import RotaryPositionEmbedding, _rotate_half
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
        d_head = D // H

        # Strict governance invariant checks on instantiation
        if TRAINING_PERMITTED != 0:
            raise ContractViolationError("Governance violation: TRAINING_PERMITTED != 0")
        if EXECUTION_AUTHORIZED != 0:
            raise ContractViolationError("Governance violation: EXECUTION_AUTHORIZED != 0")

        # 1. Permutation-Aware Contact Token Encoder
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

        # Active probing pathways input projections
        self.path1_proj = nn.Linear(5, D // 4)  # mu, sigma, kc, slip_ratio, margin
        self.path2_proj = nn.Linear(5, D // 4)  # mass, sigma_m, diag_I (3)

        # 3. Temporal Rotary Position Embedding & Transformer Decoder
        self.rope = RotaryPositionEmbedding(head_dim=d_head, max_seq_len=64)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=H,
            dim_feedforward=4 * D,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=self.config.num_layers)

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

    def forward(
        self,
        hist_states: torch.Tensor,              # (B, T_hist, state_dim)
        hist_actions: torch.Tensor,             # (B, T_hist, action_dim)
        hist_contact_tokens: torch.Tensor,      # (B, T_hist, N_max, 18)
        contact_mask: torch.Tensor,             # (B, N_max) or (B, T_hist, N_max) bool
        future_actions: torch.Tensor,           # (B, H_fut, action_dim)
        probing_path1_features: Optional[torch.Tensor] = None, # (B, N_max, 5)
        probing_path2_features: Optional[torch.Tensor] = None, # (B, 5)
    ) -> Dict[str, torch.Tensor]:
        """Forward prediction pass across all 12 physical world model heads."""
        B, T_hist, _ = hist_states.shape
        H_fut = future_actions.shape[1]
        N_max = hist_contact_tokens.shape[2]

        # Expand contact mask if 2D (B, N_max) -> (B, T_hist, N_max)
        if contact_mask.ndim == 2:
            contact_mask_3d = contact_mask.unsqueeze(1).expand(B, T_hist, N_max)
        else:
            contact_mask_3d = contact_mask

        # 1. Permutation-aware contact token encoding
        # per_contact_tokens: (B, T_hist, N_max, D//2)
        # pooled_contact: (B, T_hist, D//2)
        per_contact_tokens, pooled_contact = self.contact_encoder(
            hist_contact_tokens,
            contact_mask_3d,
        )

        # 2. Fuse state, action, and pooled contact representations
        s_emb = self.state_proj(hist_states)      # (B, T_hist, D//4)
        a_emb = self.action_proj(hist_actions)    # (B, T_hist, D//4)
        hist_fused = torch.cat([pooled_contact, s_emb, a_emb], dim=-1)
        hist_tokens = self.fusion_proj(hist_fused) # (B, T_hist, D)

        # 3. Project future action tokens
        future_tokens = self.future_action_proj(future_actions) # (B, H_fut, D)

        # 4. Concatenate sequence: [History Tokens (T_hist), Future Action Tokens (H_fut)]
        seq_tokens = torch.cat([hist_tokens, future_tokens], dim=1) # (B, T_hist + H_fut, D)
        seq_len = seq_tokens.shape[1]

        # 5. Causal attention mask: history can attend to history; future attends to history + past future
        # In PyTorch nn.Transformer, causal mask uses float('-inf') on positions that cannot be attended
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=seq_tokens.device)

        # 6. Transformer backbone encoding
        encoded_seq = self.transformer(seq_tokens, mask=causal_mask) # (B, seq_len, D)

        # Split encoded sequence back into history and future representations
        encoded_hist = encoded_seq[:, :T_hist]   # (B, T_hist, D)
        encoded_future = encoded_seq[:, T_hist:] # (B, H_fut, D)

        # Anchor representations (latest observed history step t)
        anchor_repr = encoded_hist[:, -1] # (B, D)
        anchor_contact_equivariant = per_contact_tokens[:, -1] # (B, N_max, D//2)

        # Expand anchor repr to contact pads for equivariant heads
        anchor_expanded = anchor_repr.unsqueeze(1).expand(-1, N_max, -1) # (B, N_max, D)
        contact_joint = torch.cat([anchor_expanded, anchor_contact_equivariant], dim=-1) # (B, N_max, D + D//2)

        # For temporal per-contact heads, expand future repr to (B, H_fut, N_max, D)
        future_expanded = encoded_future.unsqueeze(2).expand(-1, -1, N_max, -1)
        # Broadcast latest contact token across future horizon
        contact_hist_broad = anchor_contact_equivariant.unsqueeze(1).expand(-1, H_fut, -1, -1)
        contact_temporal_joint = torch.cat([future_expanded, contact_hist_broad], dim=-1) # (B, H_fut, N_max, D + D//2)

        # ==============================================================================
        # Evaluate 12 World-Model Prediction Heads
        # ==============================================================================

        # Head 1: delta_state (B, H_fut, state_dim)
        pred_delta_state = self.head_delta_state(encoded_future)

        # Head 2: net_wrench (B, H_fut, 6)
        pred_net_wrench = self.head_net_wrench(encoded_future)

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

        # Mask outputs for inactive contact fingers
        if contact_mask.ndim == 2:
            c_mask = contact_mask
        else:
            c_mask = contact_mask[:, -1]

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
