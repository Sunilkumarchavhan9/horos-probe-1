"""CPU-only unit tests for HOROS PROBE-1 PyTorch world model baseline & inference contract."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_3D = REPO_ROOT / "Research-003" / "src"
if str(SRC_3D) not in sys.path:
    sys.path.insert(0, str(SRC_3D))

from probe1_3d.probe1_pytorch_world_model import (  # noqa: E402
    INFERENCE_CONTRACT_VERSION,
    Probe1InferenceRequest,
    Probe1InferenceResponse,
    Probe1ModelConfig,
    Probe1PyTorchWorldModel,
)
from probe1_3d.world_model_interface import WorldModelInput  # noqa: E402


@pytest.mark.skipif(torch is None, reason="PyTorch not installed in lightweight CPU CI.")
@pytest.mark.parametrize("arch", ["residual_mlp", "gru", "transformer"])
def test_pytorch_world_model_forward_backward_and_reproducibility(arch: str):
    cfg = Probe1ModelConfig(
        architecture=arch,  # type: ignore[arg-type]
        obs_dim=34,
        action_dim=7,
        state_dim=34,
        context_dim=8,
        history_len=6,
        horizon=5,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        seed=42,
    )
    m1 = Probe1PyTorchWorldModel(cfg)
    m2 = Probe1PyTorchWorldModel(cfg)
    m1.eval()
    m2.eval()

    obs = torch.randn(2, 6, 34)
    act = torch.randn(2, 5, 7)
    ctx = torch.randn(2, 8)
    out1 = m1(obs, act, ctx)
    out2 = m2(obs, act, ctx)
    assert torch.allclose(out1["predicted_states"], out2["predicted_states"])
    assert out1["predicted_states"].shape == (2, 5, 34)
    assert bool((out1["state_uncertainty_std"] > 0.0).all())

    m1.train()
    out_train = m1(obs, act, ctx)
    tgt_states = torch.randn(2, 5, 34)
    tgt_modes = torch.randint(0, 5, (2, 5))
    tgt_fails = torch.randint(0, 2, (2, 5)).float()
    losses = m1.compute_loss(out_train, tgt_states, target_modes=tgt_modes, target_failures=tgt_fails)
    losses["total_loss"].backward()
    assert all(p.grad is not None for p in m1.parameters() if p.requires_grad)


@pytest.mark.skipif(torch is None, reason="PyTorch not installed in lightweight CPU CI.")
def test_pytorch_world_model_checkpoint_save_load_and_protocol(tmp_path: Path):
    cfg = Probe1ModelConfig(architecture="gru", obs_dim=12, action_dim=4, state_dim=12, context_dim=0, history_len=4, horizon=3, hidden_dim=16, num_layers=1)
    model = Probe1PyTorchWorldModel(cfg)
    ckpt = tmp_path / "probe1.pt"
    manifest_path = tmp_path / "probe1_manifest.json"
    manifest = model.save_checkpoint(ckpt, manifest_path=manifest_path)

    loaded = Probe1PyTorchWorldModel.load_checkpoint(ckpt, expected_sha256=manifest["checkpoint_sha256"])
    batch = WorldModelInput(
        obs_history=np.zeros((1, 4, 12), dtype=np.float32),
        actions=np.ones((1, 3, 4), dtype=np.float32),
    )
    p1 = model.predict(batch)
    p2 = loaded.predict(batch)
    assert np.allclose(p1.predicted_states, p2.predicted_states)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        Probe1PyTorchWorldModel.load_checkpoint(ckpt, expected_sha256="0" * 64)


def test_versioned_inference_contract_validation():
    obs = np.zeros((1, 4, 12), dtype=np.float32)
    act = np.zeros((1, 3, 4), dtype=np.float32)
    req = Probe1InferenceRequest(
        contract_version=INFERENCE_CONTRACT_VERSION,
        model_version="probe1_world_model_v0.1",
        obs_history=obs,
        actions=act,
    )
    resp = Probe1InferenceResponse(
        contract_version=req.contract_version,
        model_version=req.model_version,
        predicted_states=np.zeros((1, 3, 12), dtype=np.float32),
        state_uncertainty_std=np.ones((1, 3, 12), dtype=np.float32),
        availability={"states": "AVAILABLE"},
    )
    assert resp.contract_version == INFERENCE_CONTRACT_VERSION

    with pytest.raises(ValueError, match="Unsupported inference contract"):
        Probe1InferenceRequest(
            contract_version="invalid_v0",
            model_version="probe1_world_model_v0.1",
            obs_history=obs,
            actions=act,
        )
