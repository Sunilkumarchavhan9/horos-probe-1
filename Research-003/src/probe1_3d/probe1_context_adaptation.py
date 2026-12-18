"""Experimental bounded online physical-context adaptation for PROBE-1.

Preserves original model weights completely frozen and updates only a bounded
context vector c_adapted when prediction mismatch exceeds threshold.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from probe1_3d.probe1_pytorch_world_model import Probe1PyTorchWorldModel
from probe1_3d.probe1_training_pipeline import TrainOnlyNormalizer


@dataclass(frozen=True)
class AdaptationConfig:
    """Configuration for bounded online physical-context adaptation."""

    mismatch_mse_threshold: float = 1e-4
    num_context_steps: int = 8
    step_size: float = 0.05
    max_context_delta_norm: float = 1.5
    context_min: float = -3.0
    context_max: float = 3.0


@dataclass(frozen=True)
class AdaptationLogRecord:
    """Immutable audit record for one online context-adaptation event."""

    timestamp_utc: str
    mismatch_detected: bool
    before_mse: float
    after_mse: float
    improved: bool
    delta_context_norm: float
    accepted_adaptation: bool
    reason: str


class OnlineContextAdapter:
    """Bounded context-only adapter that never mutates Probe1PyTorchWorldModel weights."""

    def __init__(
        self,
        model: Probe1PyTorchWorldModel,
        normalizer: TrainOnlyNormalizer,
        *,
        config: Optional[AdaptationConfig] = None,
        device: str = "cpu",
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for OnlineContextAdapter.")
        self.model = model
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.normalizer = normalizer
        self.config = config or AdaptationConfig()
        self.device = device
        self.adaptation_logs: List[AdaptationLogRecord] = []

    def adapt_and_reevaluate(
        self,
        *,
        obs_seq: np.ndarray,
        action_seq: np.ndarray,
        observed_target: np.ndarray,
        initial_context: np.ndarray,
        candidate_actions: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Compare prediction vs observation, adapt bounded context if needed, and re-evaluate."""
        if torch is None:
            raise ImportError("PyTorch is required for OnlineContextAdapter.")

        obs_t = torch.from_numpy(
            (obs_seq - self.normalizer.obs_mean) / self.normalizer.obs_std
        ).to(device=self.device, dtype=torch.float32)
        act_t = torch.from_numpy(
            (action_seq - self.normalizer.act_mean) / self.normalizer.act_std
        ).to(device=self.device, dtype=torch.float32)
        tgt_t = torch.from_numpy(
            (observed_target - self.normalizer.state_mean) / self.normalizer.state_std
        ).to(device=self.device, dtype=torch.float32)
        c0_np = np.asarray(initial_context, dtype=np.float32)
        c0_t = torch.from_numpy(c0_np).to(device=self.device, dtype=torch.float32)

        with torch.no_grad():
            pred0 = self.model.forward(obs_t, act_t, c0_t)["predicted_states"]
            before_mse = float(torch.mean((pred0 - tgt_t) ** 2).item())

        mismatch = before_mse > self.config.mismatch_mse_threshold
        if not mismatch:
            rec = AdaptationLogRecord(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                mismatch_detected=False,
                before_mse=before_mse,
                after_mse=before_mse,
                improved=False,
                delta_context_norm=0.0,
                accepted_adaptation=False,
                reason="prediction_within_threshold",
            )
            self.adaptation_logs.append(rec)
            return {
                "adapted_context_norm": c0_np,
                "candidate_predictions": None,
                "log": asdict(rec),
            }

        c_var = c0_t.clone().detach().requires_grad_(True)
        for _ in range(self.config.num_context_steps):
            pred = self.model.forward(obs_t, act_t, c_var)["predicted_states"]
            loss = torch.mean((pred - tgt_t) ** 2)
            grad = torch.autograd.grad(loss, c_var)[0]
            with torch.no_grad():
                c_next = c_var - self.config.step_size * grad
                delta = c_next - c0_t
                d_norm = torch.norm(delta, dim=-1, keepdim=True).clamp(min=1e-8)
                scale = torch.clamp(self.config.max_context_delta_norm / d_norm, max=1.0)
                c_next = c0_t + delta * scale
                c_next = torch.clamp(c_next, self.config.context_min, self.config.context_max)
            c_var = c_next.detach().requires_grad_(True)

        with torch.no_grad():
            pred_after = self.model.forward(obs_t, act_t, c_var)["predicted_states"]
            after_mse = float(torch.mean((pred_after - tgt_t) ** 2).item())
            delta_norm = float(torch.norm(c_var - c0_t).item())

        improved = after_mse < before_mse
        final_c = c_var.detach() if improved else c0_t
        rec = AdaptationLogRecord(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            mismatch_detected=True,
            before_mse=before_mse,
            after_mse=after_mse,
            improved=improved,
            delta_context_norm=delta_norm if improved else 0.0,
            accepted_adaptation=improved,
            reason="context_adapted" if improved else "rejected_no_accuracy_gain",
        )
        self.adaptation_logs.append(rec)

        cand_preds = None
        if candidate_actions is not None:
            cand_t = torch.from_numpy(
                (candidate_actions - self.normalizer.act_mean) / self.normalizer.act_std
            ).to(device=self.device, dtype=torch.float32)
            obs_rep = obs_t.expand(cand_t.shape[0], -1, -1)
            c_rep = final_c.expand(cand_t.shape[0], -1)
            with torch.no_grad():
                cand_out = self.model.forward(obs_rep, cand_t, c_rep)
                cand_preds = (
                    cand_out["predicted_states"].detach().cpu().numpy() * self.normalizer.state_std[None, None, :]
                    + self.normalizer.state_mean[None, None, :]
                )

        return {
            "adapted_context_norm": final_c.cpu().numpy(),
            "candidate_predictions": cand_preds,
            "log": asdict(rec),
        }
