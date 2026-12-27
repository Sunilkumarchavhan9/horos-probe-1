"""Phase 1.9 tests: native Franka 14-D/7-D HCTT-256 world model & CUDA qualification.

Uses explicitly labeled SYNTHETIC tensors strictly for software qualification —
NOT real simulator observations or evidence of learned dynamics.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

if importlib.util.find_spec("torch") is None:
    pytest.skip("torch not installed in this environment (use .venv-torch).", allow_module_level=True)

import torch  # type: ignore

from probe1_world_model.franka_hctt_world_model import (
    FrankaHCTTWorldModel,
    load_franka_hctt_checkpoint,
    save_franka_hctt_checkpoint,
)
from probe1_world_model.franka_task_contract import FRANKA_PREDICTION_HORIZONS


def _make_batch(device: torch.device, batch_size: int = 2, h_fut: int = 20, seed: int = 123):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "hist_states": torch.randn((batch_size, 10, 14), generator=g).to(device),
        "hist_mask": torch.ones((batch_size, 10), dtype=torch.bool, device=device),
        "future_actions": torch.randn((batch_size, h_fut, 7), generator=g).to(device),
        "future_action_mask": torch.ones((batch_size, h_fut), dtype=torch.bool, device=device),
        "target_states": torch.randn((batch_size, h_fut, 14), generator=g).to(device),
    }


def test_franka_hctt_contract_horizons_and_validation() -> None:
    model = FrankaHCTTWorldModel()
    model.eval()
    b = _make_batch(torch.device("cpu"), batch_size=2, h_fut=20)
    with torch.no_grad():
        out = model(b["hist_states"], b["hist_mask"], b["future_actions"], b["future_action_mask"])
    assert out["pred_next_states"].shape == (2, 20, 14)
    assert out["pred_state_logvar"].shape == (2, 20, 14)
    assert out["uncertainty_calibrated"] is False
    assert tuple(sorted(out["horizon_predictions"].keys())) == FRANKA_PREDICTION_HORIZONS
    for h in FRANKA_PREDICTION_HORIZONS:
        assert out["horizon_predictions"][h].shape == (2, 14)

    # Reject non-finite input
    bad = b["hist_states"].clone()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        model(bad, b["hist_mask"], b["future_actions"], b["future_action_mask"])

    # Reject wrong state dim
    with pytest.raises(ValueError, match="shape"):
        model(torch.zeros((2, 10, 15)), b["hist_mask"], b["future_actions"], b["future_action_mask"])


def test_action_conditioning_and_causal_no_future_leakage() -> None:
    torch.manual_seed(7)
    model = FrankaHCTTWorldModel()
    model.eval()
    b = _make_batch(torch.device("cpu"), batch_size=2, h_fut=10)
    alt_actions = b["future_actions"].clone()
    alt_actions[:, 0, 0] += 1.0  # change action at step 0

    with torch.no_grad():
        o1 = model(b["hist_states"], b["hist_mask"], b["future_actions"], b["future_action_mask"])
        o2 = model(b["hist_states"], b["hist_mask"], alt_actions, b["future_action_mask"])
    # Changing future action MUST change prediction
    assert float(torch.max(torch.abs(o1["pred_next_states"] - o2["pred_next_states"])).item()) > 1e-4

    # Causal check: changing action at step t=9 must NOT affect prediction at steps 0..8
    late_actions = b["future_actions"].clone()
    late_actions[:, 9, :] += 5.0
    with torch.no_grad():
        o3 = model(b["hist_states"], b["hist_mask"], late_actions, b["future_action_mask"])
    assert torch.allclose(o1["pred_next_states"][:, :9, :], o3["pred_next_states"][:, :9, :], atol=1e-6)


def test_masked_optional_wrench_cannot_leak_into_predictions() -> None:
    torch.manual_seed(11)
    model = FrankaHCTTWorldModel()
    model.eval()
    b = _make_batch(torch.device("cpu"), batch_size=2, h_fut=10)
    w_mask = torch.zeros((2, 10), dtype=torch.bool)
    w_nan = torch.full((2, 10, 6), float("nan"))
    w_big = torch.full((2, 10, 6), 999.0)
    with torch.no_grad():
        o_nan = model(b["hist_states"], b["hist_mask"], b["future_actions"], b["future_action_mask"], hist_wrenches=w_nan, hist_wrench_mask=w_mask)
        o_big = model(b["hist_states"], b["hist_mask"], b["future_actions"], b["future_action_mask"], hist_wrenches=w_big, hist_wrench_mask=w_mask)
    assert torch.allclose(o_nan["pred_next_states"], o_big["pred_next_states"], atol=1e-7)
    assert o_nan["optional_signal_availability"]["hist_wrenches"] is False


def test_franka_hctt_cuda_forward_backward_checkpoint_roundtrip(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable.")
    device = torch.device("cuda:0")
    torch.manual_seed(3402026)
    model = FrankaHCTTWorldModel().to(device)
    b = _make_batch(device, batch_size=4, h_fut=20)

    model.train()
    out1 = model(b["hist_states"], b["hist_mask"], b["future_actions"], b["future_action_mask"])
    loss1 = torch.mean((out1["pred_next_states"] - b["target_states"]) ** 2)
    assert bool(torch.isfinite(loss1).item())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    opt.zero_grad()
    loss1.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(bool(torch.isfinite(g).all().item()) for g in grads)
    assert any(float(g.norm().item()) > 0.0 for g in grads)
    opt.step()

    ckpt = save_franka_hctt_checkpoint(tmp_path / "franka_hctt_synth.pt", model, metadata={"synthetic": True})
    reloaded, _ = load_franka_hctt_checkpoint(ckpt, device=device)
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        r1 = model(b["hist_states"], b["hist_mask"], b["future_actions"], b["future_action_mask"])["pred_next_states"]
        r2 = reloaded(b["hist_states"], b["hist_mask"], b["future_actions"], b["future_action_mask"])["pred_next_states"]
    assert float(torch.max(torch.abs(r1 - r2)).item()) == 0.0
