"""PROBE-1 Action-Conditioned Physical World Model Interface & Baselines.

Formalizes:
    p_theta(s_{t+1:t+H}, f_{t+1:t+H}, m_{t+1:t+H} | o_{t-k:t}, a_{t:t+H-1}, c)

Provides consistent interfaces for:
1. PersistenceZeroDeltaBaseline
2. MLPDynamicsPredictor
3. GRUDynamicsPredictor
4. HCTT256BaselineWrapper (adapter interface to frozen HCTT-256 baseline)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - CPU CI without torch installed
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


@dataclass(frozen=True)
class WorldModelInput:
    """Strictly causal input window (no future observation leakage)."""

    obs_history: np.ndarray              # (B, k, obs_dim)
    actions: np.ndarray                  # (B, H, action_dim)
    context: Optional[np.ndarray] = None # (B, context_dim) or None
    obs_timestamps_s: Optional[np.ndarray] = None     # (B, k)
    action_timestamps_s: Optional[np.ndarray] = None  # (B, H)

    def __post_init__(self) -> None:
        obs = np.asarray(self.obs_history)
        act = np.asarray(self.actions)
        if obs.ndim != 3:
            raise ValueError(f"obs_history must be 3D (B, k, obs_dim), got {obs.shape}.")
        if act.ndim != 3:
            raise ValueError(f"actions must be 3D (B, H, action_dim), got {act.shape}.")
        if obs.shape[0] != act.shape[0]:
            raise ValueError(f"Batch size mismatch: obs {obs.shape[0]} vs actions {act.shape[0]}.")
        if not bool(np.isfinite(obs).all()) or not bool(np.isfinite(act).all()):
            raise ValueError("obs_history and actions must contain finite values.")
        if self.context is not None:
            ctx = np.asarray(self.context)
            if ctx.ndim != 2 or ctx.shape[0] != obs.shape[0]:
                raise ValueError(f"context must have shape (B, context_dim), got {ctx.shape}.")
            if not bool(np.isfinite(ctx).all()):
                raise ValueError("context must contain finite values.")
        if self.obs_timestamps_s is not None and self.action_timestamps_s is not None:
            ot = np.asarray(self.obs_timestamps_s)
            at = np.asarray(self.action_timestamps_s)
            if bool((ot[:, -1] > at[:, 0]).any()):
                raise ValueError("Future observation leakage detected: obs_timestamps_s[-1] > action_timestamps_s[0].")


@dataclass(frozen=True)
class WorldModelPrediction:
    """Action-conditioned multi-horizon prediction with explicit uncertainty and availability."""

    predicted_states: np.ndarray          # (B, H, state_dim)
    state_uncertainty_std: np.ndarray     # (B, H, state_dim), strictly > 0
    predicted_forces: Optional[np.ndarray] = None  # (B, H, force_dim) or None
    predicted_modes: Optional[np.ndarray] = None   # (B, H, num_modes) logits or None
    model_name: str = "unknown"
    availability: Dict[str, str] = field(
        default_factory=lambda: {"states": "AVAILABLE", "forces": "UNAVAILABLE", "modes": "UNAVAILABLE"}
    )

    def __post_init__(self) -> None:
        st = np.asarray(self.predicted_states)
        std = np.asarray(self.state_uncertainty_std)
        if st.ndim != 3 or std.shape != st.shape:
            raise ValueError(f"State/uncertainty shape mismatch: {st.shape} vs {std.shape}.")
        if not bool(np.isfinite(st).all()) or not bool(np.isfinite(std).all()):
            raise ValueError("predicted_states and state_uncertainty_std must be finite.")
        if bool((std <= 0.0).any()):
            raise ValueError("state_uncertainty_std must be strictly positive.")


class WorldModelProtocol(ABC):
    """Abstract interface shared by all PROBE-1 world model candidates and baselines."""

    @abstractmethod
    def predict(self, batch: WorldModelInput) -> WorldModelPrediction:
        """Predict future physical states, uncertainty, and optional forces/modes."""


class PersistenceZeroDeltaBaseline(WorldModelProtocol):
    """Zero-delta persistence baseline: predicts s_{t+h} = s_t for all h in 1..H."""

    def __init__(self, state_dim: int, default_std: float = 1.0) -> None:
        if state_dim <= 0 or default_std <= 0.0:
            raise ValueError("state_dim and default_std must be positive.")
        self.state_dim = state_dim
        self.default_std = float(default_std)

    def predict(self, batch: WorldModelInput) -> WorldModelPrediction:
        b, h, _ = batch.actions.shape
        if batch.obs_history.shape[2] < self.state_dim:
            raise ValueError("obs_history feature dim < state_dim.")
        last_state = batch.obs_history[:, -1, : self.state_dim]
        pred_states = np.repeat(last_state[:, None, :], h, axis=1).astype(np.float32)
        pred_std = np.full((b, h, self.state_dim), self.default_std, dtype=np.float32)
        return WorldModelPrediction(
            predicted_states=pred_states,
            state_uncertainty_std=pred_std,
            model_name="PersistenceZeroDeltaBaseline",
            availability={"states": "AVAILABLE", "forces": "UNAVAILABLE", "modes": "UNAVAILABLE"},
        )


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class MLPDynamicsPredictor(WorldModelProtocol):
    """Simple MLP action-conditioned dynamics & uncertainty baseline (CPU NumPy + optional Torch)."""

    def __init__(
        self,
        *,
        obs_dim: int,
        history_len: int,
        action_dim: int,
        horizon: int,
        state_dim: int,
        context_dim: int = 0,
        num_modes: int = 5,
        hidden_dim: int = 128,
        seed: int = 42,
    ) -> None:
        self.obs_dim = obs_dim
        self.history_len = history_len
        self.action_dim = action_dim
        self.horizon = horizon
        self.state_dim = state_dim
        self.context_dim = context_dim
        self.num_modes = num_modes

        in_dim = (history_len * obs_dim) + (horizon * action_dim) + context_dim
        rng = np.random.default_rng(seed)
        self.w1 = (rng.normal(0.0, 1.0 / np.sqrt(in_dim), size=(in_dim, hidden_dim))).astype(np.float32)
        self.b1 = np.zeros((hidden_dim,), dtype=np.float32)
        self.w2 = (rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, hidden_dim))).astype(np.float32)
        self.b2 = np.zeros((hidden_dim,), dtype=np.float32)
        self.w_state = (rng.normal(0.0, 0.05, size=(hidden_dim, horizon * state_dim))).astype(np.float32)
        self.w_std = (rng.normal(0.0, 0.05, size=(hidden_dim, horizon * state_dim))).astype(np.float32)
        self.w_mode = (rng.normal(0.0, 0.05, size=(hidden_dim, horizon * num_modes))).astype(np.float32)

    def predict(self, batch: WorldModelInput) -> WorldModelPrediction:
        b = batch.obs_history.shape[0]
        parts = [batch.obs_history.reshape(b, -1).astype(np.float32), batch.actions.reshape(b, -1).astype(np.float32)]
        if self.context_dim > 0:
            ctx = (
                np.asarray(batch.context, dtype=np.float32)
                if batch.context is not None
                else np.zeros((b, self.context_dim), dtype=np.float32)
            )
            parts.append(ctx)
        x = np.concatenate(parts, axis=-1)
        h1 = _silu(x @ self.w1 + self.b1)
        h2 = _silu(h1 @ self.w2 + self.b2)
        states = (h2 @ self.w_state).reshape(b, self.horizon, self.state_dim)
        std = (_softplus(h2 @ self.w_std) + 1e-4).reshape(b, self.horizon, self.state_dim)
        modes = (h2 @ self.w_mode).reshape(b, self.horizon, self.num_modes)
        return WorldModelPrediction(
            predicted_states=states,
            state_uncertainty_std=std,
            predicted_modes=modes,
            model_name="MLPDynamicsPredictor",
            availability={"states": "AVAILABLE", "forces": "UNAVAILABLE", "modes": "AVAILABLE"},
        )


class GRUDynamicsPredictor(WorldModelProtocol):
    """Recurrent GRU action-conditioned dynamics & uncertainty baseline (CPU NumPy)."""

    def __init__(
        self,
        *,
        obs_dim: int,
        action_dim: int,
        state_dim: int,
        context_dim: int = 0,
        num_modes: int = 5,
        hidden_dim: int = 128,
        seed: int = 42,
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.context_dim = context_dim
        self.num_modes = num_modes
        self.hidden_dim = hidden_dim

        rng = np.random.default_rng(seed)
        step_in_dim = action_dim + context_dim
        self.w_enc = rng.normal(0.0, 1.0 / np.sqrt(obs_dim), size=(obs_dim, hidden_dim)).astype(np.float32)
        self.w_z = rng.normal(0.0, 1.0 / np.sqrt(step_in_dim + hidden_dim), size=(step_in_dim + hidden_dim, hidden_dim)).astype(np.float32)
        self.w_h = rng.normal(0.0, 1.0 / np.sqrt(step_in_dim + hidden_dim), size=(step_in_dim + hidden_dim, hidden_dim)).astype(np.float32)
        self.w_delta = rng.normal(0.0, 0.05, size=(hidden_dim, state_dim)).astype(np.float32)
        self.w_std = rng.normal(0.0, 0.05, size=(hidden_dim, state_dim)).astype(np.float32)
        self.w_mode = rng.normal(0.0, 0.05, size=(hidden_dim, num_modes)).astype(np.float32)

    def predict(self, batch: WorldModelInput) -> WorldModelPrediction:
        b, h, _ = batch.actions.shape
        hidden = np.tanh(batch.obs_history[:, -1, :].astype(np.float32) @ self.w_enc)
        cur_state = batch.obs_history[:, -1, : self.state_dim].astype(np.float32)
        ctx = (
            np.asarray(batch.context, dtype=np.float32)
            if batch.context is not None
            else np.zeros((b, self.context_dim), dtype=np.float32)
        )
        states_list, std_list, modes_list = [], [], []
        for t in range(h):
            act_t = batch.actions[:, t, :].astype(np.float32)
            step_in = np.concatenate([act_t, ctx], axis=-1) if self.context_dim > 0 else act_t
            concat = np.concatenate([step_in, hidden], axis=-1)
            z = _sigmoid(concat @ self.w_z)
            h_tilde = np.tanh(concat @ self.w_h)
            hidden = (1.0 - z) * hidden + z * h_tilde
            cur_state = cur_state + (hidden @ self.w_delta)
            states_list.append(cur_state)
            std_list.append(_softplus(hidden @ self.w_std) + 1e-4)
            modes_list.append(hidden @ self.w_mode)
        return WorldModelPrediction(
            predicted_states=np.stack(states_list, axis=1),
            state_uncertainty_std=np.stack(std_list, axis=1),
            predicted_modes=np.stack(modes_list, axis=1),
            model_name="GRUDynamicsPredictor",
            availability={"states": "AVAILABLE", "forces": "UNAVAILABLE", "modes": "AVAILABLE"},
        )


class HCTT256BaselineWrapper(WorldModelProtocol):
    """Interface wrapper exposing the 15D HCTT-256 baseline under WorldModelProtocol.

    Does not modify frozen Research-002 checkpoints; requires explicit checkpoint
    loading when full neural inference is desired.
    """

    def __init__(self, state_dim: int = 15, checkpoint_path: Optional[str] = None) -> None:
        self.state_dim = state_dim
        self.checkpoint_path = checkpoint_path

    def predict(self, batch: WorldModelInput) -> WorldModelPrediction:
        if self.checkpoint_path is None:
            raise NotImplementedError(
                "HCTT256BaselineWrapper requires a verified frozen checkpoint_path for neural rollout."
            )
        raise NotImplementedError(
            "Live HCTT-256 checkpoint inference on Experiment 01 trajectories is scheduled after live data collection."
        )


class InteractiveLearningLoopProtocol(ABC):
    """Interface specification for the 10-step PROBE-1 interactive learning loop.

    NOTE: Online learning and continual retention are NOT_IMPLEMENTED in Phase 0.4.1;
    this class defines the experimental contract only.
    """

    @abstractmethod
    def propose_and_predict(self, obs_history: np.ndarray, candidate_actions: np.ndarray) -> WorldModelPrediction:
        """Observe -> estimate state -> predict candidate action consequences."""

    @abstractmethod
    def compare_and_log_error(self, prediction: WorldModelPrediction, observed_states: np.ndarray) -> Dict[str, float]:
        """Compare prediction against actual authorized simulation outcome."""

    @abstractmethod
    def evaluate_retention(self, held_out_reference_batch: WorldModelInput) -> Dict[str, float]:
        """Measure retention of prior physical capabilities against catastrophic forgetting."""
