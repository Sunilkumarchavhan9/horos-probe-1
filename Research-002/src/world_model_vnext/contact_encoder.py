"""HOROS PROBE-1 — Permutation-Aware Variable-Contact Token Encoder.

Processes variable-count contact tokens (N in {3, 4, 5}) with contact masking:
- Pointwise linear projection per contact token
- Order-invariant set attention (DeepSets + Self-Attention without positional embeddings)
- Permutation-equivariant per-contact representations
- Permutation-invariant pooled global contact representation
- Gracefully handles missing/inactive contact pads via key padding mask
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .contact_tokens import (
    CONTACT_TOKEN_DIM,
    CONTACT_TOKEN_DIM_V1,
    CONTACT_TOKEN_DIM_V2,
    MAX_SUPPORTED_CONTACTS,
)
from .contracts import ContractViolationError


class ContactSetAttentionBlock(nn.Module):
    """Permutation-equivariant self-attention block over the set of contacts."""

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, N, D) contact embeddings
            key_padding_mask: (B, N) boolean mask where True = masked out (padding)
        """
        # Guard against rows where all positions are padded (prevents softmax NaN in MHA)
        safe_mask = key_padding_mask
        if key_padding_mask is not None:
            all_padded = key_padding_mask.all(dim=1)
            if all_padded.any():
                safe_mask = key_padding_mask.clone()
                safe_mask[all_padded, 0] = False

        residual = x
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(
            query=x_norm,
            key=x_norm,
            value=x_norm,
            key_padding_mask=safe_mask,
        )
        x = residual + attn_out
        x = x + self.mlp(self.norm2(x))
        # Zero out padding positions
        if key_padding_mask is not None:
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return x


class PermutationAwareContactEncoder(nn.Module):
    """Permutation-aware contact-token encoder for variable N in {3, 4, 5}.

    Supports both 21D (Schema v1.1.0 with 3D object-relative coordinates) and
    18D (legacy Schema v1.0.0) contact tokens when configured for v1.1.0.

    Provides:
    1. per_contact_tokens: (B, N, D) - Permutation equivariant
    2. pooled_contact_token: (B, D) - Permutation invariant
    """

    def __init__(
        self,
        token_dim: int = CONTACT_TOKEN_DIM,
        d_model: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        if token_dim not in (CONTACT_TOKEN_DIM_V1, CONTACT_TOKEN_DIM_V2):
            raise ContractViolationError(
                f"Unsupported contact token_dim={token_dim}; expected {CONTACT_TOKEN_DIM_V1} or {CONTACT_TOKEN_DIM_V2}"
            )
        self.token_dim = token_dim
        self.d_model = d_model

        # Pointwise projection: maps each contact token (21D or 18D) to d_model
        self.input_proj = nn.Sequential(
            nn.Linear(token_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Set attention blocks: no positional encoding to ensure strict permutation equivariance
        self.layers = nn.ModuleList([
            ContactSetAttentionBlock(d_model=d_model, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.out_norm = nn.LayerNorm(d_model)

        # Invariant aggregation head
        self.global_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def _align_token_dim(self, contact_tokens: torch.Tensor) -> torch.Tensor:
        """Aligns 18D legacy v1.0.0 tokens to 21D v1.1.0 by zero-padding coordinates."""
        in_dim = contact_tokens.shape[-1]
        if in_dim == self.token_dim:
            return contact_tokens
        if self.token_dim == CONTACT_TOKEN_DIM_V2 and in_dim == CONTACT_TOKEN_DIM_V1:
            pad_shape = list(contact_tokens.shape[:-1]) + [CONTACT_TOKEN_DIM_V2 - CONTACT_TOKEN_DIM_V1]
            zeros = torch.zeros(pad_shape, dtype=contact_tokens.dtype, device=contact_tokens.device)
            return torch.cat([contact_tokens, zeros], dim=-1)
        raise ContractViolationError(
            f"Incompatible contact token dimension {in_dim} for encoder expecting {self.token_dim}"
        )

    def forward(
        self,
        contact_tokens: torch.Tensor,
        contact_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes contact tokens.

        Args:
            contact_tokens: (B, N, token_dim) or (B, T, N, token_dim)
            contact_mask: (B, N) or (B, T, N) boolean mask where True = active/valid contact

        Returns:
            per_contact_tokens: (B, N, d_model) - equivariant
            pooled_token: (B, d_model) - invariant
        """
        contact_tokens = self._align_token_dim(contact_tokens)
        has_temporal = (contact_tokens.ndim == 4)
        if has_temporal:
            B, T, N, D = contact_tokens.shape
            contact_tokens = contact_tokens.reshape(B * T, N, D)
            contact_mask = contact_mask.reshape(B * T, N)

        # In PyTorch MultiheadAttention, key_padding_mask=True means IGNORE/PAD
        key_padding_mask = ~contact_mask.bool()

        # Pointwise projection
        x = self.input_proj(contact_tokens)  # (B, N, d_model)
        x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        # Equivariant set attention
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)

        per_contact = self.out_norm(x).masked_fill(key_padding_mask.unsqueeze(-1), 0.0)  # (B, N, d_model)

        # Masked average pooling (Strictly Permutation Invariant)
        mask_weights = contact_mask.float().unsqueeze(-1)  # (B, N, 1)
        has_any_contact = (mask_weights.sum(dim=1) > 0.0)  # (B, 1)
        valid_counts = mask_weights.sum(dim=1).clamp(min=1.0)  # (B, 1)
        pooled = (per_contact * mask_weights).sum(dim=1) / valid_counts  # (B, d_model)
        pooled = self.global_proj(pooled) * has_any_contact.float()

        if has_temporal:
            per_contact = per_contact.view(B, T, N, self.d_model)
            pooled = pooled.view(B, T, self.d_model)

        return per_contact, pooled
