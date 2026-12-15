"""HOROS PROBE-1 Configurable PyTorch World Model Baseline & Versioned Inference Contract.

Builds directly on `WorldModelInput`, `WorldModelPrediction`, and `WorldModelProtocol`
without duplicating existing NumPy baselines or Experiment 01 data contracts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - lightweight CPU CI without torch installed
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from probe1_3d.world_model_interface import (
    WorldModelInput,
    WorldModelPrediction,
    WorldModelProtocol,
)

INFERENCE_CONTRACT_VERSION = "probe1_infer_v1"
MODEL_SCHEMA_VERSION = "probe1_world_model_v0.1"


@dataclass(frozen=True)
class Probe1ModelConfig:
    """Configuration for configurable HOROS PROBE-1 PyTorch world-model architectures."""

    architecture: Literal["residual_mlp", "gru", "transformer"] = "gru"
    obs_dim: int = 34          # e.g. 7 q + 7 dq + 10 ee + 10 obj (or 37 with net contact force)
    action_dim: int = 7        # 7-DoF Franka joint target or delta pose
    state_dim: int = 34        # future physical state dimension
    context_dim: int = 8       # PhysicalContextSpec conditioning vector
    history_len: int = 10      # causal observation window k
    horizon: int = 10          # rollout horizon H
    hidden_dim: int = 128
    num_layers: int = 2
    num_heads: int = 4
    num_modes: int = 5         # operational_mode 0..4
    min_std: float = 1e-4
    seed: int = 3402026
    model_version: str = MODEL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.architecture not in ("residual_mlp", "gru", "transformer"):
            raise ValueError(f"Unsupported architecture: {self.architecture!r}")
        for name, val in (
            ("obs_dim", self.obs_dim),
            ("action_dim", self.action_dim),
            ("state_dim", self.state_dim),
            ("history_len", self.history_len),
            ("horizon", self.horizon),
            ("hidden_dim", self.hidden_dim),
            ("num_layers", self.num_layers),
            ("num_modes", self.num_modes),
        ):
            if val <= 0:
                raise ValueError(f"{name} must be > 0, got {val}.")
        if self.context_dim < 0:
            raise ValueError("context_dim must be >= 0.")
        if self.architecture == "transformer" and self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads for transformer.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def config_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


_MODEL_BASES: Tuple[Any, ...] = (nn.Module, WorldModelProtocol) if nn is not None else (WorldModelProtocol,)


class Probe1PyTorchWorldModel(*_MODEL_BASES):  # type: ignore[misc]
    """Modular action-conditioned PyTorch world model with uncertainty, contact-mode, and failure heads."""

    def __init__(self, config: Probe1ModelConfig) -> None:
        if torch is None or nn is None:
            raise ImportError("PyTorch is required to instantiate Probe1PyTorchWorldModel.")
        super().__init__()
        torch.manual_seed(config.seed)
        self.config = config
        h = config.hidden_dim

        self.obs_proj = nn.Linear(config.obs_dim, h)
        self.act_proj = nn.Linear(config.action_dim, h)
        self.ctx_proj = nn.Linear(config.context_dim, h) if config.context_dim > 0 else None

        if config.architecture == "residual_mlp":
            self.history_encoder: nn.Module = nn.Sequential(
                nn.Linear(config.history_len * h, h),
                nn.SiLU(),
                nn.Linear(h, h),
                nn.SiLU(),
            )
        elif config.architecture == "gru":
            self.history_encoder = nn.GRU(
                input_size=h,
                hidden_size=h,
                num_layers=config.num_layers,
                batch_first=True,
            )
        else:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=h,
                nhead=config.num_heads,
                dim_feedforward=h * 2,
                batch_first=True,
                activation="gelu",
            )
            self.history_encoder = nn.TransformerEncoder(enc_layer, num_layers=config.num_layers)

        self.rollout_gru = nn.GRU(input_size=h * 2, hidden_size=h, num_layers=1, batch_first=True)
        # Canonical base-state projection (replaces accidental slicing when obs_dim != state_dim)
        self.base_state_proj = nn.Linear(config.obs_dim, config.state_dim, bias=False)
        with torch.no_grad():
            self.base_state_proj.weight.zero_()
            diag_n = min(config.obs_dim, config.state_dim)
            for idx in range(diag_n):
                self.base_state_proj.weight[idx, idx] = 1.0
        self.state_delta_head = nn.Linear(h, config.state_dim)
        self.uncertainty_std_head = nn.Linear(h, config.state_dim)
        self.mode_logits_head = nn.Linear(h, config.num_modes)
        self.failure_logit_head = nn.Linear(h, 1)

    def _encode_history(self, obs_history: torch.Tensor, context: Optional[torch.Tensor]) -> torch.Tensor:
        bsz = obs_history.shape[0]
        obs_emb = F.silu(self.obs_proj(obs_history))  # (B, k, h)
        if self.config.architecture == "residual_mlp":
            z = self.history_encoder(obs_emb.reshape(bsz, -1))
        elif self.config.architecture == "gru":
            _, h_n = self.history_encoder(obs_emb)
            z = h_n[-1]
        else:
            enc = self.history_encoder(obs_emb)
            z = enc[:, -1, :]
        if self.ctx_proj is not None and context is not None:
            z = z + F.silu(self.ctx_proj(context))
        return z  # (B, h)

    def _validate_inputs(
        self,
        obs_history: torch.Tensor,
        actions: torch.Tensor,
        context: Optional[torch.Tensor],
    ) -> None:
        if obs_history.ndim != 3 or obs_history.shape[-1] != self.config.obs_dim:
            raise ValueError(
                f"obs_history must have shape (B, k, {self.config.obs_dim}), got {tuple(obs_history.shape)}."
            )
        if obs_history.shape[1] <= 0:
            raise ValueError("obs_history history length k must be >= 1.")
        if self.config.architecture == "residual_mlp" and obs_history.shape[1] != self.config.history_len:
            raise ValueError(
                f"residual_mlp requires history_len={self.config.history_len}, got {obs_history.shape[1]}."
            )
        if actions.ndim != 3 or actions.shape[0] != obs_history.shape[0] or actions.shape[2] != self.config.action_dim:
            raise ValueError(
                f"actions must have shape ({obs_history.shape[0]}, H, {self.config.action_dim}), got {tuple(actions.shape)}."
            )
        if actions.shape[1] <= 0:
            raise ValueError("actions rollout horizon H must be >= 1.")
        if context is not None:
            if self.config.context_dim == 0:
                raise ValueError("Received context tensor while config.context_dim == 0.")
            if context.ndim != 2 or context.shape != (obs_history.shape[0], self.config.context_dim):
                raise ValueError(
                    f"context must have shape ({obs_history.shape[0]}, {self.config.context_dim}), got {tuple(context.shape)}."
                )

    def forward(
        self,
        obs_history: torch.Tensor,
        actions: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass returning state predictions, positive std, mode logits, and failure logits."""
        self._validate_inputs(obs_history, actions, context)
        bsz, horizon, _ = actions.shape
        z = self._encode_history(obs_history, context)  # (B, h)
        act_emb = F.silu(self.act_proj(actions))        # (B, H, h)
        z_rep = z.unsqueeze(1).expand(bsz, horizon, -1) # (B, H, h)
        roll_in = torch.cat([z_rep, act_emb], dim=-1)   # (B, H, 2h)
        roll_out, _ = self.rollout_gru(roll_in, z.unsqueeze(0))

        base_state = self.base_state_proj(obs_history[:, -1, :]).unsqueeze(1)
        deltas = self.state_delta_head(roll_out)
        predicted_states = base_state + deltas
        state_std = F.softplus(self.uncertainty_std_head(roll_out)) + self.config.min_std
        mode_logits = self.mode_logits_head(roll_out)
        failure_logits = self.failure_logit_head(roll_out).squeeze(-1)
        return {
            "predicted_states": predicted_states,
            "state_uncertainty_std": state_std,
            "mode_logits": mode_logits,
            "failure_logits": failure_logits,
        }

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        target_states: torch.Tensor,
        target_modes: Optional[torch.Tensor] = None,
        target_failures: Optional[torch.Tensor] = None,
        *,
        state_mask: Optional[torch.Tensor] = None,
        mode_mask: Optional[torch.Tensor] = None,
        failure_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute masked Gaussian NLL state transition loss plus optional masked contact/failure losses."""
        mu = outputs["predicted_states"]
        std = outputs["state_uncertainty_std"]
        var = std * std
        raw_nll = 0.5 * (torch.log(var) + ((target_states - mu) ** 2) / var)
        raw_mse = (mu - target_states) ** 2
        if state_mask is not None:
            sm = state_mask.float()
            if sm.ndim == 2:
                sm = sm.unsqueeze(-1).expand_as(raw_nll)
            denom = sm.sum().clamp_min(1.0)
            nll = (raw_nll * sm).sum() / denom
            mse = (raw_mse * sm).sum() / denom
        else:
            nll = raw_nll.mean()
            mse = raw_mse.mean()
        total = nll

        mode_loss = torch.zeros((), dtype=mu.dtype, device=mu.device)
        if target_modes is not None:
            raw_ce = F.cross_entropy(
                outputs["mode_logits"].reshape(-1, self.config.num_modes),
                target_modes.reshape(-1).long(),
                reduction="none",
            )
            if mode_mask is not None:
                mm = mode_mask.reshape(-1).float()
                if float(mm.sum().item()) > 0.0:
                    mode_loss = (raw_ce * mm).sum() / mm.sum().clamp_min(1.0)
                    total = total + 0.1 * mode_loss
            else:
                mode_loss = raw_ce.mean()
                total = total + 0.1 * mode_loss

        fail_loss = torch.zeros((), dtype=mu.dtype, device=mu.device)
        if target_failures is not None:
            raw_bce = F.binary_cross_entropy_with_logits(
                outputs["failure_logits"],
                target_failures.float(),
                reduction="none",
            )
            if failure_mask is not None:
                fm = failure_mask.float()
                if float(fm.sum().item()) > 0.0:
                    fail_loss = (raw_bce * fm).sum() / fm.sum().clamp_min(1.0)
                    total = total + 0.1 * fail_loss
            else:
                fail_loss = raw_bce.mean()
                total = total + 0.1 * fail_loss

        return {
            "total_loss": total,
            "state_nll": nll,
            "state_mse": mse,
            "mode_ce": mode_loss,
            "failure_bce": fail_loss,
        }

    def _no_grad_predict(self, batch: WorldModelInput) -> WorldModelPrediction:
        self.eval()
        obs_t = torch.as_tensor(batch.obs_history, dtype=torch.float32)
        act_t = torch.as_tensor(batch.actions, dtype=torch.float32)
        ctx_t = torch.as_tensor(batch.context, dtype=torch.float32) if batch.context is not None else None
        out = self.forward(obs_t, act_t, ctx_t)
        return WorldModelPrediction(
            predicted_states=out["predicted_states"].cpu().numpy(),
            state_uncertainty_std=out["state_uncertainty_std"].cpu().numpy(),
            predicted_forces=None,
            predicted_modes=out["mode_logits"].cpu().numpy(),
            model_name=f"probe1_pytorch_{self.config.architecture}",
            availability={"states": "AVAILABLE", "forces": "UNAVAILABLE", "modes": "AVAILABLE"},
        )

    def predict(self, batch: WorldModelInput) -> WorldModelPrediction:
        if torch is None:
            raise ImportError("PyTorch is required for Probe1PyTorchWorldModel.predict().")
        with torch.no_grad():
            return self._no_grad_predict(batch)

    def save_checkpoint(self, ckpt_path: Path, *, manifest_path: Optional[Path] = None) -> Dict[str, Any]:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_schema_version": self.config.model_version,
            "config": self.config.to_dict(),
            "config_sha256": self.config.config_sha256(),
            "state_dict": self.state_dict(),
        }
        torch.save(payload, ckpt_path)
        sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        manifest = {
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": sha,
            "config_sha256": payload["config_sha256"],
            "architecture": self.config.architecture,
            "model_schema_version": self.config.model_version,
        }
        if manifest_path is not None:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    @classmethod
    def load_checkpoint(cls, ckpt_path: Path, *, expected_sha256: Optional[str] = None) -> "Probe1PyTorchWorldModel":
        if expected_sha256 is not None:
            actual_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            if actual_sha.lower() != expected_sha256.strip().lower():
                raise ValueError(f"Checkpoint SHA-256 mismatch: {actual_sha} != {expected_sha256}.")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = Probe1ModelConfig(**payload["config"])
        model = cls(cfg)
        model.load_state_dict(payload["state_dict"])
        return model


@dataclass(frozen=True)
class Probe1InferenceRequest:
    """Versioned inference contract for future Python/C++ SDKs and enterprise APIs."""

    contract_version: str
    model_version: str
    obs_history: np.ndarray
    actions: np.ndarray
    context: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.contract_version != INFERENCE_CONTRACT_VERSION:
            raise ValueError(f"Unsupported inference contract version: {self.contract_version!r}")
        WorldModelInput(obs_history=self.obs_history, actions=self.actions, context=self.context)


@dataclass(frozen=True)
class Probe1InferenceResponse:
    """Versioned inference output carrying predictions, uncertainty, and model provenance."""

    contract_version: str
    model_version: str
    predicted_states: np.ndarray
    state_uncertainty_std: np.ndarray
    predicted_mode_logits: Optional[np.ndarray] = None
    availability: Dict[str, str] = field(default_factory=dict)
