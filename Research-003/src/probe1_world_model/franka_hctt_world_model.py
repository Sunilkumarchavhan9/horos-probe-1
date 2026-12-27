"""Native Franka Panda 7-DoF HCTT-256 World Model (Phase 1.9).

Reuses the existing Research-002 HCTT-256 temporal decoder backbone components
(``RotaryPositionEmbedding``, ``HCTTDecoderLayer``, ``build_causal_history_future_mask``)
directly — zero duplicated Transformer implementation and zero changes to Research-002.

Native Phase 1.6 contract ``franka_7dof_joint_state_v1.0``:
  - state_dim = 14: [q_rad (7), dq_rad_s (7)]
  - action_dim = 7: [q_target_rad (7)]
  - history_horizon = 10
  - max_future_horizon = 20
  - prediction_horizons = (1, 3, 5, 10, 20)
  - Optional historical wrench (6-D) strictly gated by explicit boolean mask so
    unavailable measurements are NEVER mistaken for observed zeros.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from probe1_world_model.franka_task_contract import (
    FRANKA_ACTION_DIM,
    FRANKA_HISTORY_HORIZON,
    FRANKA_MAX_FUTURE_HORIZON,
    FRANKA_PREDICTION_HORIZONS,
    FRANKA_STATE_DIM,
    FRANKA_TASK_CONTRACT_VERSION,
)


def _ensure_research002_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    r002_src = repo_root / "Research-002" / "src"
    if str(r002_src) not in sys.path:
        sys.path.insert(0, str(r002_src))


_ensure_research002_on_path()
from world_model_vnext.contracts import LOCKED_HCTT_CONFIG  # type: ignore  # noqa: E402
from world_model_vnext.hctt import (  # type: ignore  # noqa: E402
    HCTTDecoderLayer,
    RotaryPositionEmbedding,
    build_causal_history_future_mask,
)


class FrankaHCTTWorldModel(nn.Module):
    """Action-conditioned Franka Panda 7-DoF world model reusing HCTT-256 backbone."""

    contract_version: str = FRANKA_TASK_CONTRACT_VERSION
    state_dim: int = FRANKA_STATE_DIM
    action_dim: int = FRANKA_ACTION_DIM
    history_horizon: int = FRANKA_HISTORY_HORIZON
    max_future_horizon: int = FRANKA_MAX_FUTURE_HORIZON
    prediction_horizons: Tuple[int, ...] = FRANKA_PREDICTION_HORIZONS

    def __init__(
        self,
        *,
        d_model: int = LOCKED_HCTT_CONFIG.d_model,
        num_layers: int = LOCKED_HCTT_CONFIG.num_layers,
        num_heads: int = LOCKED_HCTT_CONFIG.num_heads,
        d_head: int = LOCKED_HCTT_CONFIG.d_head,
        ffn_mult: int = LOCKED_HCTT_CONFIG.ffn_mult,
        dropout: float = LOCKED_HCTT_CONFIG.dropout,
        rope_theta: float = LOCKED_HCTT_CONFIG.rope_theta,
    ) -> None:
        super().__init__()
        if d_model != num_heads * d_head:
            raise ValueError(f"d_model ({d_model}) must equal num_heads * d_head ({num_heads * d_head}).")
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_head = d_head
        self.ffn_mult = ffn_mult

        # Native Franka 14-D state and 7-D action input projections
        self.state_in_proj = nn.Sequential(
            nn.Linear(self.state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.prev_action_in_proj = nn.Sequential(
            nn.Linear(self.action_dim, d_model // 2),
            nn.GELU(),
        )
        self.future_action_in_proj = nn.Sequential(
            nn.Linear(self.action_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Optional 6-D wrench projection strictly zeroed out when mask is False
        self.wrench_in_proj = nn.Sequential(
            nn.Linear(6, d_model // 2),
            nn.GELU(),
        )
        # Explicit 1-D availability indicator projection for optional wrench
        self.wrench_avail_proj = nn.Linear(1, d_model // 2)

        # History fusion: state(D) + prev_action(D/2) + masked_wrench(D/2) + avail(D/2) = 2.5*D
        fused_dim = d_model + (d_model // 2) * 3
        self.history_token_fusion = nn.Sequential(
            nn.Linear(fused_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.future_horizon_embedding = nn.Embedding(self.max_future_horizon, d_model)
        self.token_type_embedding = nn.Embedding(2, d_model)  # 0=history, 1=future_action

        # Reused HCTT-256 RoPE + Pre-LN causal Transformer decoder stack
        self.rope = RotaryPositionEmbedding(
            head_dim=d_head,
            max_seq_len=self.history_horizon + self.max_future_horizon + 8,
            theta=rope_theta,
        )
        self.layers = nn.ModuleList(
            [
                HCTTDecoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_head=d_head,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                    rope=self.rope,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Residual kinematics prediction head + heteroscedastic log-variance head
        self.state_delta_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.state_dim),
        )
        self.state_logvar_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, self.state_dim),
        )

    def _validate_inputs(
        self,
        hist_states: torch.Tensor,
        hist_mask: torch.Tensor,
        future_actions: torch.Tensor,
        future_action_mask: torch.Tensor,
        hist_prev_actions: Optional[torch.Tensor],
        hist_wrenches: Optional[torch.Tensor],
        hist_wrench_mask: Optional[torch.Tensor],
    ) -> None:
        if hist_states.ndim != 3 or hist_states.shape[1:] != (self.history_horizon, self.state_dim):
            raise ValueError(
                f"hist_states must have shape (B, {self.history_horizon}, {self.state_dim}), got {tuple(hist_states.shape)}."
            )
        b = hist_states.shape[0]
        if hist_mask.shape != (b, self.history_horizon):
            raise ValueError(f"hist_mask must have shape ({b}, {self.history_horizon}), got {tuple(hist_mask.shape)}.")
        if not bool(torch.all(hist_mask[:, -1]).item()):
            raise ValueError("Anchor observation hist_mask[:, -1] must be True for every sample.")
        if future_actions.ndim != 3 or future_actions.shape[0] != b or future_actions.shape[2] != self.action_dim:
            raise ValueError(
                f"future_actions must have shape ({b}, H_fut, {self.action_dim}), got {tuple(future_actions.shape)}."
            )
        h_fut = future_actions.shape[1]
        if h_fut < 1 or h_fut > self.max_future_horizon:
            raise ValueError(f"future_actions horizon H_fut={h_fut} must lie in [1, {self.max_future_horizon}].")
        if future_action_mask.shape != (b, h_fut):
            raise ValueError(
                f"future_action_mask must have shape ({b}, {h_fut}), got {tuple(future_action_mask.shape)}."
            )
        for name, t in (
            ("hist_states", hist_states),
            ("future_actions", future_actions),
        ):
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Non-finite values detected in '{name}'.")
        if hist_prev_actions is not None:
            if hist_prev_actions.shape != (b, self.history_horizon, self.action_dim):
                raise ValueError(f"hist_prev_actions shape mismatch: {tuple(hist_prev_actions.shape)}.")
            if not bool(torch.isfinite(hist_prev_actions).all().item()):
                raise ValueError("Non-finite values detected in 'hist_prev_actions'.")
        if hist_wrenches is not None:
            if hist_wrenches.shape != (b, self.history_horizon, 6):
                raise ValueError(f"hist_wrenches shape mismatch: {tuple(hist_wrenches.shape)}.")
            if hist_wrench_mask is None or hist_wrench_mask.shape != (b, self.history_horizon):
                raise ValueError("hist_wrench_mask (B, H_hist) is required whenever hist_wrenches is supplied.")
            # Validate finiteness strictly on entries marked available
            if bool(hist_wrench_mask.any().item()):
                avail_vals = hist_wrenches[hist_wrench_mask.bool()]
                if not bool(torch.isfinite(avail_vals).all().item()):
                    raise ValueError("Non-finite values detected in available 'hist_wrenches' entries.")

    def forward(
        self,
        hist_states: torch.Tensor,
        hist_mask: torch.Tensor,
        future_actions: torch.Tensor,
        future_action_mask: torch.Tensor,
        *,
        hist_prev_actions: Optional[torch.Tensor] = None,
        hist_wrenches: Optional[torch.Tensor] = None,
        hist_wrench_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Causal action-conditioned multi-horizon forward pass."""
        self._validate_inputs(
            hist_states,
            hist_mask,
            future_actions,
            future_action_mask,
            hist_prev_actions,
            hist_wrenches,
            hist_wrench_mask,
        )
        b, h_hist, _ = hist_states.shape
        h_fut = future_actions.shape[1]
        device = hist_states.device
        dtype = hist_states.dtype

        if hist_prev_actions is None:
            pa_emb = torch.zeros((b, h_hist, self.d_model // 2), device=device, dtype=dtype)
        else:
            pa_emb = self.prev_action_in_proj(hist_prev_actions)

        if hist_wrenches is None or hist_wrench_mask is None:
            w_mask_f = torch.zeros((b, h_hist, 1), device=device, dtype=dtype)
            w_emb = torch.zeros((b, h_hist, self.d_model // 2), device=device, dtype=dtype)
        else:
            w_mask_b = hist_wrench_mask.bool().unsqueeze(-1)
            w_mask_f = w_mask_b.to(dtype=dtype)
            # Replace masked-out entries with safe zeros BEFORE projection so NaN/arbitrary values NEVER leak
            safe_w = torch.where(w_mask_b, hist_wrenches, torch.zeros_like(hist_wrenches))
            w_emb = self.wrench_in_proj(safe_w) * w_mask_f

        w_avail_emb = self.wrench_avail_proj(w_mask_f)
        s_emb = self.state_in_proj(hist_states)

        hist_fused = torch.cat((s_emb, pa_emb, w_emb, w_avail_emb), dim=-1)
        hist_type = self.token_type_embedding(torch.zeros((b, h_hist), dtype=torch.long, device=device))
        hist_tokens = (self.history_token_fusion(hist_fused) + hist_type) * hist_mask.unsqueeze(-1).to(dtype=dtype)

        fut_steps = torch.arange(h_fut, dtype=torch.long, device=device).unsqueeze(0).expand(b, h_fut)
        fut_type = self.token_type_embedding(torch.ones((b, h_fut), dtype=torch.long, device=device))
        fut_tokens = (
            self.future_action_in_proj(future_actions)
            + self.future_horizon_embedding(fut_steps)
            + fut_type
        ) * future_action_mask.unsqueeze(-1).to(dtype=dtype)

        seq = torch.cat((hist_tokens, fut_tokens), dim=1)
        attn_mask = build_causal_history_future_mask(hist_mask, future_action_mask)
        for layer in self.layers:
            seq = layer(seq, attn_mask)
        seq = self.final_norm(seq)
        fut_hidden = seq[:, h_hist:, :]

        anchor = hist_states[:, -1, :].unsqueeze(1)
        pred_state_deltas = self.state_delta_head(fut_hidden)
        pred_next_states = anchor + torch.cumsum(pred_state_deltas, dim=1)
        pred_state_logvar = torch.clamp(self.state_logvar_head(fut_hidden), min=-10.0, max=6.0)
        pred_state_std_mean = torch.mean(torch.exp(0.5 * pred_state_logvar), dim=-1)

        horizon_predictions = {
            h: pred_next_states[:, h - 1, :]
            for h in self.prediction_horizons
            if h <= h_fut
        }

        return {
            "contract_version": self.contract_version,
            "pred_next_states": pred_next_states,
            "pred_state_deltas": pred_state_deltas,
            "pred_state_logvar": pred_state_logvar,
            "pred_state_std_mean": pred_state_std_mean,
            "uncertainty_calibrated": False,
            "horizon_predictions": horizon_predictions,
            "optional_signal_availability": {
                "hist_wrenches": hist_wrenches is not None and bool(hist_wrench_mask.any().item()),
                "hist_prev_actions": hist_prev_actions is not None,
            },
        }


def save_franka_hctt_checkpoint(
    path: Path,
    model: FrankaHCTTWorldModel,
    *,
    normalizer_state: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "contract_version": model.contract_version,
            "state_dim": model.state_dim,
            "action_dim": model.action_dim,
            "history_horizon": model.history_horizon,
            "max_future_horizon": model.max_future_horizon,
            "d_model": model.d_model,
            "num_layers": model.num_layers,
            "num_heads": model.num_heads,
            "d_head": model.d_head,
            "ffn_mult": model.ffn_mult,
            "state_dict": model.state_dict(),
            "normalizer_state": normalizer_state,
            "metadata": metadata or {},
        },
        path,
    )
    return path


def load_franka_hctt_checkpoint(
    path: Path,
    *,
    device: str | torch.device = "cpu",
) -> Tuple[FrankaHCTTWorldModel, Dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("contract_version") != FRANKA_TASK_CONTRACT_VERSION:
        raise ValueError(f"Unsupported checkpoint contract_version: {payload.get('contract_version')!r}.")
    model = FrankaHCTTWorldModel(
        d_model=int(payload["d_model"]),
        num_layers=int(payload["num_layers"]),
        num_heads=int(payload["num_heads"]),
        d_head=int(payload["d_head"]),
        ffn_mult=int(payload["ffn_mult"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    return model, payload
