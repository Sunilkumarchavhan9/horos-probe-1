"""Phase 0.4.8 CPU-only tests for canonical data adapter, masked losses, training, evaluation, and preflight."""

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
SCRIPTS_3D = REPO_ROOT / "Research-003" / "scripts"
for p in (str(SRC_3D), str(SCRIPTS_3D)):
    if p not in sys.path:
        sys.path.insert(0, p)

import probe1_training_preflight as train_pf  # noqa: E402
from probe1_3d.data_storage import MultimodalEpisodePayload, save_episode_hdf5  # noqa: E402
from probe1_3d.probe1_data_adapter import (  # noqa: E402
    CANONICAL_STATE_DIM,
    CANONICAL_STATE_FEATURES_37D,
    build_causal_training_windows,
    load_hdf5_episode_for_probe1,
    normalize_quat_wxyz,
    split_episodes_by_config,
)
from probe1_3d.probe1_pytorch_world_model import Probe1ModelConfig, Probe1PyTorchWorldModel  # noqa: E402
from probe1_3d.probe1_training_pipeline import (  # noqa: E402
    Probe1TrainingConfig,
    evaluate_probe1_prediction,
    train_probe1_world_model,
)


def _write_synthetic_hdf5_episode(path: Path, ep_id: str, cfg_id: str, t_steps: int = 30, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    ts = np.arange(t_steps, dtype=np.float64) * 0.05
    q = rng.normal(0.0, 0.1, (t_steps, 7)).astype(np.float32)
    dq = rng.normal(0.0, 0.1, (t_steps, 7)).astype(np.float32)
    ee_pos = rng.normal(0.5, 0.05, (t_steps, 3)).astype(np.float32)
    ee_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (t_steps, 1))
    ee_vel = rng.normal(0.0, 0.05, (t_steps, 3)).astype(np.float32)
    obj_pos = rng.normal(0.5, 0.05, (t_steps, 3)).astype(np.float32)
    obj_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (t_steps, 1))
    obj_vel = rng.normal(0.0, 0.05, (t_steps, 3)).astype(np.float32)
    obj_ang = rng.normal(0.0, 0.05, (t_steps, 3)).astype(np.float32)
    sub = rng.normal(0.0, 0.1, (t_steps, 5, 7)).astype(np.float32)
    payload = MultimodalEpisodePayload(
        episode_id=ep_id,
        group_id=cfg_id,
        seed=seed,
        task="peg_in_hole",
        stratum="nominal",
        asset_revision="rev1",
        simulator_version="5.1.0",
        camera_calibration={"ok": True},
        observables={
            "timestamps_s": ts,
            "joint_pos_rad": q,
            "joint_vel_rad_s": dq,
            "ee_pos_m": ee_pos,
            "ee_quat_wxyz": ee_quat,
            "ee_vel_m_s": ee_vel,
            "control_subactions": sub,
            "operational_mode": np.zeros((t_steps,), dtype=np.int64),
        },
        privileged_targets={
            "object_pos_m": obj_pos,
            "object_quat_wxyz": obj_quat,
            "object_lin_vel_m_s": obj_vel,
            "object_ang_vel_rad_s": obj_ang,
        },
    )
    save_episode_hdf5(path, payload)


def test_canonical_37d_adapter_quat_norm_and_label_masking(tmp_path: Path):
    assert len(CANONICAL_STATE_FEATURES_37D) == CANONICAL_STATE_DIM == 37
    q = normalize_quat_wxyz(np.array([-2.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert np.allclose(q, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    ep_paths = []
    for i in range(6):
        p = tmp_path / f"ep_{i}.h5"
        _write_synthetic_hdf5_episode(p, f"ep_{i}", f"cfg_{i}", t_steps=30, seed=10 + i)
        ep_paths.append(p)

    eps = [load_hdf5_episode_for_probe1(p) for p in ep_paths]
    assert eps[0].label_availability["contact_events"] == "NOT_AVAILABLE"
    assert eps[0].label_availability["recovery_labels"] == "NOT_IMPLEMENTED"

    splits = split_episodes_by_config(eps, seed=7)
    tr_cfgs = {e.config_id for e in splits["train"]}
    va_cfgs = {e.config_id for e in splits["val"]}
    te_cfgs = {e.config_id for e in splits["test"]}
    assert not (tr_cfgs & va_cfgs)
    assert not (tr_cfgs & te_cfgs)
    assert not (va_cfgs & te_cfgs)

    win_ds = build_causal_training_windows(splits["train"], history_len=4, horizon=5)
    assert win_ds.target_states.shape[-1] == 37
    # Without verified contact/failure labels, masks must be strictly 0.0
    assert float(win_ds.mode_mask.sum()) == 0.0
    assert float(win_ds.failure_mask.sum()) == 0.0


@pytest.mark.skipif(torch is None, reason="PyTorch not installed in lightweight CPU CI.")
def test_model_base_state_proj_shape_validation_and_masked_losses():
    cfg = Probe1ModelConfig(architecture="gru", obs_dim=40, action_dim=7, state_dim=37, context_dim=8, history_len=4, horizon=5, hidden_dim=32, num_layers=1)
    model = Probe1PyTorchWorldModel(cfg)
    obs = torch.randn(2, 4, 40)
    act = torch.randn(2, 5, 7)
    ctx = torch.randn(2, 8)
    out = model(obs, act, ctx)
    assert out["predicted_states"].shape == (2, 5, 37)

    with pytest.raises(ValueError, match="obs_history"):
        model(torch.randn(2, 4, 39), act, ctx)

    losses = model.compute_loss(
        out,
        torch.randn(2, 5, 37),
        torch.zeros(2, 5, dtype=torch.long),
        torch.zeros(2, 5),
        mode_mask=torch.zeros(2, 5),
        failure_mask=torch.zeros(2, 5),
    )
    assert float(losses["mode_ce"].item()) == 0.0
    assert float(losses["failure_bce"].item()) == 0.0
    assert torch.allclose(losses["total_loss"], losses["state_nll"])


@pytest.mark.skipif(torch is None, reason="PyTorch not installed in lightweight CPU CI.")
def test_end_to_end_hdf5_train_resume_and_multi_horizon_eval(tmp_path: Path):
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()
    for i in range(6):
        _write_synthetic_hdf5_episode(ds_dir / f"ep_{i}.h5", f"ep_{i}", f"cfg_{i}", t_steps=32, seed=100 + i)

    eps = [load_hdf5_episode_for_probe1(ds_dir / f"ep_{i}.h5") for i in range(6)]
    splits = split_episodes_by_config(eps, seed=99)
    tr_ds = build_causal_training_windows(splits["train"], history_len=4, horizon=20)
    va_ds = build_causal_training_windows(splits["val"], history_len=4, horizon=20)
    te_ds = build_causal_training_windows(splits["test"], history_len=4, horizon=20)

    model_cfg = Probe1ModelConfig(architecture="gru", obs_dim=37, action_dim=7, state_dim=37, context_dim=8, history_len=4, horizon=20, hidden_dim=32, num_layers=1)
    tr_cfg = Probe1TrainingConfig(epochs=2, batch_size=8, lr=1e-3, seed=42)
    out_dir = tmp_path / "run1"
    res1 = train_probe1_world_model(model_cfg, tr_cfg, tr_ds, va_ds, output_dir=out_dir)
    assert res1["best_ckpt"].exists()
    assert (out_dir / "training_manifest.json").exists()

    # Resume training from last.pt
    res2 = train_probe1_world_model(model_cfg, Probe1TrainingConfig(epochs=1, batch_size=8), tr_ds, va_ds, output_dir=tmp_path / "run2", resume_from=res1["last_ckpt"])
    assert res2["best_ckpt"].exists()

    # Multi-horizon evaluation H=1,3,5,10,20
    norm_te_in = res1["normalizer"].transform_input(te_ds.inputs)
    pred = res1["normalizer"].inverse_transform_prediction(res1["model"].predict(norm_te_in))
    eval_res = evaluate_probe1_prediction(pred.predicted_states, pred.state_uncertainty_std, te_ds.target_states, horizons=(1, 3, 5, 10, 20))
    assert set(eval_res["horizons"].keys()) == {"H=1", "H=3", "H=5", "H=10", "H=20"}


def test_training_readiness_preflight_fails_closed_on_missing_dir(tmp_path: Path):
    cfg = Probe1ModelConfig(obs_dim=37, state_dim=37)
    res = train_pf.evaluate_training_readiness(dataset_dir=tmp_path / "missing", model_cfg=cfg, require_gpu=False)
    assert res["ready"] is False
    assert res["status"] == "BLOCKED"
    assert any("missing" in r.lower() for r in res["blocking_reasons"])
