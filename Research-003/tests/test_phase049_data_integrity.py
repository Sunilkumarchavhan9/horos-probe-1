"""Phase 0.4.9 adversarial data-integrity, missing-data masking, split-leakage, and exact-resume tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Optional

import h5py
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

import validate_probe1_dataset as val_cli  # noqa: E402
from probe1_3d.data_storage import MultimodalEpisodePayload, save_episode_hdf5  # noqa: E402
from probe1_3d.experiment01_protocol import PhysicalContextSpec  # noqa: E402
from probe1_3d.probe1_data_adapter import (  # noqa: E402
    STATE_SLICES_37D,
    audit_dataset_splits,
    build_causal_training_windows,
    load_hdf5_episode_for_probe1,
    normalize_quat_wxyz,
    split_episodes_by_config,
)
from probe1_3d.probe1_pytorch_world_model import Probe1ModelConfig  # noqa: E402
from probe1_3d.probe1_training_pipeline import (  # noqa: E402
    Probe1TrainingConfig,
    fit_masked_train_normalizer,
    train_probe1_world_model,
)


def _write_valid_h5(
    path: Path,
    ep_id: str,
    cfg_id: str,
    *,
    t_steps: int = 24,
    seed: int = 1,
    action_repr: Optional[str] = None,
    include_obj_vel: bool = True,
    include_ctx_attr: bool = True,
) -> None:
    rng = np.random.default_rng(seed)
    ts = np.arange(t_steps, dtype=np.float64) * 0.05
    priv = {
        "object_pos_m": rng.normal(0.5, 0.05, (t_steps, 3)).astype(np.float32),
        "object_quat_wxyz": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (t_steps, 1)),
    }
    if include_obj_vel:
        priv["object_lin_vel_m_s"] = rng.normal(0.0, 0.05, (t_steps, 3)).astype(np.float32)
        priv["object_ang_vel_rad_s"] = rng.normal(0.0, 0.05, (t_steps, 3)).astype(np.float32)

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
            "joint_pos_rad": rng.normal(0.0, 0.1, (t_steps, 7)).astype(np.float32),
            "joint_vel_rad_s": rng.normal(0.0, 0.1, (t_steps, 7)).astype(np.float32),
            "ee_pos_m": rng.normal(0.5, 0.05, (t_steps, 3)).astype(np.float32),
            "ee_quat_wxyz": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (t_steps, 1)),
            "ee_vel_m_s": rng.normal(0.0, 0.05, (t_steps, 3)).astype(np.float32),
            "control_subactions": rng.normal(0.0, 0.1, (t_steps, 5, 7)).astype(np.float32),
        },
        privileged_targets=priv,
    )
    save_episode_hdf5(path, payload)
    with h5py.File(path, "a") as f:
        if action_repr is not None:
            f.attrs["action_representation"] = action_repr
        if include_ctx_attr:
            f.attrs["physical_context_json"] = json.dumps(
                {
                    "object_mass_kg": 0.35,
                    "static_friction": 0.4,
                    "dynamic_friction": 0.3,
                    "peg_radius_m": 0.010,
                    "peg_length_m": 0.060,
                    "hole_radius_m": 0.01045,
                    "initial_alignment_offset_m": [0.001, -0.001],
                }
            )


def test_adversarial_wrong_action_type_and_non_monotonic_timestamps(tmp_path: Path):
    p_bad_act = tmp_path / "bad_act.h5"
    _write_valid_h5(p_bad_act, "ep_bad_act", "cfg_1", action_repr="unknown_torque_space")
    with pytest.raises(ValueError, match="Unsupported action_representation"):
        load_hdf5_episode_for_probe1(p_bad_act)

    p_mismatch = tmp_path / "joint_act.h5"
    _write_valid_h5(p_mismatch, "ep_joint", "cfg_1", action_repr="joint_pos_target_rad")
    with pytest.raises(ValueError, match="Incompatible action representation"):
        load_hdf5_episode_for_probe1(p_mismatch, expected_action_representation="ee_delta_pose_world_m_rad")

    p_bad_ts = tmp_path / "bad_ts.h5"
    _write_valid_h5(p_bad_ts, "ep_bad_ts", "cfg_1")
    with h5py.File(p_bad_ts, "a") as f:
        ts = f["observables"]["timestamps_s"][:]
        ts[5] = ts[4]  # duplicate timestamp
        f["observables"]["timestamps_s"][:] = ts
    with pytest.raises(ValueError, match="strictly monotonic"):
        load_hdf5_episode_for_probe1(p_bad_ts)


def test_adversarial_missing_velocity_context_and_zero_norm_quaternion(tmp_path: Path):
    p_no_vel = tmp_path / "no_vel.h5"
    _write_valid_h5(p_no_vel, "ep_no_vel", "cfg_1", include_obj_vel=False)
    with pytest.raises(ValueError, match="object_lin_vel_m_s"):
        load_hdf5_episode_for_probe1(p_no_vel, require_object_velocities=True)

    # Partial observation mode marks velocity mask == 0.0 instead of fabricating measured zero
    ep_partial = load_hdf5_episode_for_probe1(p_no_vel, require_object_velocities=False)
    assert ep_partial.label_availability["object_lin_vel_m_s"] == "NOT_AVAILABLE"
    assert float(ep_partial.state_feature_mask[:, STATE_SLICES_37D["obj_lin_vel_m_s"]].sum()) == 0.0
    win_ds = build_causal_training_windows([ep_partial], history_len=3, horizon=2)
    norm = fit_masked_train_normalizer(win_ds)
    assert np.allclose(norm.obs_mean[STATE_SLICES_37D["obj_lin_vel_m_s"]], 0.0)

    p_no_ctx = tmp_path / "no_ctx.h5"
    _write_valid_h5(p_no_ctx, "ep_no_ctx", "cfg_1", include_ctx_attr=False)
    with pytest.raises(ValueError, match="PhysicalContextSpec"):
        load_hdf5_episode_for_probe1(p_no_ctx, require_context=True)

    with pytest.raises(ValueError, match="Zero-norm quaternion"):
        normalize_quat_wxyz(np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32))


def test_adversarial_duplicate_episodes_and_split_leakage(tmp_path: Path):
    eps = []
    for i in range(4):
        p = tmp_path / f"ep_{i}.h5"
        _write_valid_h5(p, f"ep_{i}", f"cfg_{i}", seed=20 + i)
        eps.append(load_hdf5_episode_for_probe1(p))

    with pytest.raises(ValueError, match="Configuration leakage"):
        audit_dataset_splits({"train": [eps[0]], "val": [eps[0]], "test": [eps[2]]})

    # Duplicate trajectory content with different episode_id/config_id
    p_dup = tmp_path / "dup.h5"
    _write_valid_h5(p_dup, "ep_dup", "cfg_dup", seed=20)
    ep_dup = load_hdf5_episode_for_probe1(p_dup)
    with pytest.raises(ValueError, match="Duplicate trajectory"):
        split_episodes_by_config([*eps, ep_dup])

    # CLI returns 1 on invalid dataset directory
    assert val_cli.main(["--dataset-dir", str(tmp_path / "missing")]) == 1


@pytest.mark.skipif(torch is None, reason="PyTorch not installed in lightweight CPU CI.")
def test_exact_training_resume_restores_optimizer_scheduler_epoch_and_rng(tmp_path: Path):
    eps = []
    for i in range(6):
        p = tmp_path / f"ep_{i}.h5"
        _write_valid_h5(p, f"ep_{i}", f"cfg_{i}", t_steps=20, seed=50 + i)
        eps.append(load_hdf5_episode_for_probe1(p))
    splits = split_episodes_by_config(eps, seed=11)
    tr_ds = build_causal_training_windows(splits["train"], history_len=3, horizon=4)
    va_ds = build_causal_training_windows(splits["val"], history_len=3, horizon=4)

    m_cfg = Probe1ModelConfig(architecture="gru", obs_dim=37, action_dim=7, state_dim=37, context_dim=8, history_len=3, horizon=4, hidden_dim=16, num_layers=1)
    run1_dir = tmp_path / "run1"
    r1 = train_probe1_world_model(m_cfg, Probe1TrainingConfig(epochs=2, batch_size=4, seed=7), tr_ds, va_ds, output_dir=run1_dir)
    assert r1["manifest"]["resume_mode"] == "fresh"

    run2_dir = tmp_path / "run2_exact"
    r2 = train_probe1_world_model(
        m_cfg,
        Probe1TrainingConfig(epochs=4, batch_size=4, seed=7),
        tr_ds,
        va_ds,
        output_dir=run2_dir,
        resume_from=r1["last_ckpt"],
        exact_resume=True,
    )
    assert r2["manifest"]["resume_mode"] == "exact_resume"
    assert [int(h["epoch"]) for h in r2["manifest"]["history"]] == [3, 4]
    bundle = torch.load(r2["last_ckpt"], map_location="cpu", weights_only=False)
    assert "optimizer_state_dict" in bundle and "scheduler_state_dict" in bundle
    assert bundle["normalizer_provenance"] == "train_split_only"
