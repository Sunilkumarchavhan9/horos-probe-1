"""Phase 2 integration tests: probe1_unified_embodied_v1.0 → FrankaHCTTWorldModel + baselines."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

if importlib.util.find_spec("torch") is None:
    pytest.skip("torch not installed in this environment (use .venv-torch).", allow_module_level=True)

import torch

from probe1_world_model.franka_hctt_world_model import FrankaHCTTWorldModel
from probe1_world_model.unified_embodied_contract import (
    UNIFIED_CONTRACT_VERSION,
    UNIFIED_COORDINATE_FRAME,
    UNIFIED_UNITS,
    WALL_FILTER_NAMES,
    EmbodimentSpec,
    UnifiedEpisodeRecord,
    adapt_franka_step_to_unified,
)
from probe1_world_model.unified_hctt_bridge import (
    adapt_windows_to_franka_hctt_batch,
    audit_episode_split_isolation,
    build_unified_causal_windows,
    evaluate_multistep_predictions,
    predict_constant_velocity_baseline,
    predict_persistence_baseline,
)


def _make_episode(n_steps: int = 35, *, include_friction: bool = True, episode_id: str = "ep_syn_00") -> UnifiedEpisodeRecord:
    emb = EmbodimentSpec(
        embodiment_id="franka_panda_7dof",
        dof=7,
        joint_names=tuple(f"panda_joint{i + 1}" for i in range(7)),
        end_effector_frame="panda_hand",
    )
    steps = []
    for i in range(n_steps):
        q = [0.01 * i] * 7
        dq = [0.05] * 7
        raw = {
            "control_step_idx": i,
            "timestamp_ns": (i + 1) * 10_000_000,
            "control_dt_s": 0.01,
            "q_rad": q,
            "dq_rad_s": dq,
            "q_target_rad": [0.01 * (i + 1)] * 7,
            "peg_tip_position_m": [0.48, 0.0, 0.05],
            "peg_root_quat_wxyz": [0.0, 1.0, 0.0, 0.0],
            "per_filter_vectors_n": [[0.0, 0.0, 2.0 if i >= 20 else 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }
        if include_friction:
            raw["per_filter_friction_vectors_n"] = [[-0.5 if i >= 20 else 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        steps.append(adapt_franka_step_to_unified(raw))
    return UnifiedEpisodeRecord(
        contract_version=UNIFIED_CONTRACT_VERSION,
        episode_id=episode_id,
        embodiment=emb,
        units=dict(UNIFIED_UNITS),
        coordinate_frame=UNIFIED_COORDINATE_FRAME,
        filter_names=WALL_FILTER_NAMES,
        observable_steps=tuple(steps),
    )


def test_causal_windows_and_hctt_forward_integration() -> None:
    ep = _make_episode(n_steps=35, include_friction=True)
    windows = build_unified_causal_windows(ep, history_horizon=10, future_horizon=20)
    assert len(windows) == 6  # 35 - 10 - 20 + 1
    batch = adapt_windows_to_franka_hctt_batch(windows)

    assert batch["hist_states"].shape == (6, 10, 14)
    assert batch["future_actions"].shape == (6, 20, 7)
    assert batch["hist_wrenches"] is None
    assert not bool(batch["hist_wrench_mask"].any().item())

    # Smallest CPU test config of real FrankaHCTTWorldModel (reusing HCTT-256)
    model = FrankaHCTTWorldModel(d_model=64, num_layers=1, num_heads=2, d_head=32, ffn_mult=2)
    model.eval()
    with torch.no_grad():
        out = model.forward(
            batch["hist_states"],
            batch["hist_mask"],
            batch["future_actions"],
            batch["future_action_mask"],
            hist_prev_actions=batch["hist_prev_actions"],
            hist_wrenches=batch["hist_wrenches"],
            hist_wrench_mask=batch["hist_wrench_mask"],
        )
    assert out["pred_next_states"].shape == (6, 20, 14)
    assert bool(torch.isfinite(out["pred_next_states"]).all().item())
    assert out["pred_state_logvar"].shape == (6, 20, 14)
    assert bool(torch.isfinite(out["pred_state_logvar"]).all().item())
    assert out["uncertainty_calibrated"] is False
    assert out["optional_signal_availability"]["hist_wrenches"] is False


def test_missing_friction_stays_nan_and_masked_in_hctt_batch() -> None:
    ep = _make_episode(n_steps=32, include_friction=False)
    windows = build_unified_causal_windows(ep, history_horizon=10, future_horizon=20)
    batch = adapt_windows_to_franka_hctt_batch(windows)
    assert not bool(batch["mask_friction"].any().item())
    assert not bool(batch["mask_resultant"].any().item())
    assert bool(torch.isnan(batch["target_friction_w"]).all().item())
    assert bool(torch.isnan(batch["target_resultant_w"]).all().item())


def test_non_monotonic_timestamp_rejected() -> None:
    ep = _make_episode(n_steps=32)
    bad_steps = list(ep.observable_steps)
    # Force repeated timestamp
    bad_steps[5] = adapt_franka_step_to_unified(
        {
            "control_step_idx": 5,
            "timestamp_ns": bad_steps[4].timestamp_ns,
            "control_dt_s": 0.01,
            "q_rad": [0.0] * 7,
            "dq_rad_s": [0.0] * 7,
            "q_target_rad": [0.0] * 7,
        }
    )
    bad_ep = UnifiedEpisodeRecord(
        contract_version=ep.contract_version,
        episode_id="ep_bad_ts",
        embodiment=ep.embodiment,
        units=ep.units,
        coordinate_frame=ep.coordinate_frame,
        filter_names=ep.filter_names,
        observable_steps=tuple(bad_steps),
    )
    with pytest.raises(ValueError, match="Non-monotonic timestamp"):
        build_unified_causal_windows(bad_ep)


def test_baselines_and_multistep_metrics() -> None:
    ep = _make_episode(n_steps=35, include_friction=True)
    windows = build_unified_causal_windows(ep, history_horizon=10, future_horizon=20)
    batch = adapt_windows_to_franka_hctt_batch(windows)
    pers = predict_persistence_baseline(batch["hist_states"], 20)
    cvel = predict_constant_velocity_baseline(batch["hist_states"], dt_s=0.01, future_horizon=20)
    assert pers.shape == batch["target_states"].shape
    assert cvel.shape == batch["target_states"].shape
    metrics = evaluate_multistep_predictions(cvel, batch["target_states"], horizons=(1, 3, 5, 10, 20))
    assert metrics["horizons_evaluated"] == ["h1", "h3", "h5", "h10", "h20"]
    assert metrics["per_horizon"]["h1"]["q_rmse_rad"] >= 0.0


def test_split_isolation_catches_leakage() -> None:
    assert audit_episode_split_isolation(["e1", "e2"], ["e3"], ["e4"])["split_clean"] is True
    leaked = audit_episode_split_isolation(["e1", "e2"], ["e2"], ["e4"])
    assert leaked["split_clean"] is False
    assert leaked["overlaps"]["train_val"] == ["e2"]
