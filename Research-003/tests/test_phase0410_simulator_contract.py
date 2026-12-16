"""Phase 0.4.10 end-to-end simulator-to-training contract and adversarial verification tests."""

from __future__ import annotations

from pathlib import Path
import sys

import h5py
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

from probe1_3d.data_storage import save_episode_hdf5  # noqa: E402
from probe1_3d.experiment01_protocol import (  # noqa: E402
    Experiment01StepRecord,
    PhysicalContextSpec,
)
from probe1_3d.probe1_data_adapter import (  # noqa: E402
    build_causal_training_windows,
    load_hdf5_episode_for_probe1,
    split_episodes_by_config,
)
from probe1_3d.probe1_pytorch_world_model import Probe1ModelConfig  # noqa: E402
from probe1_3d.probe1_training_pipeline import (  # noqa: E402
    Probe1TrainingConfig,
    evaluate_probe1_prediction,
    train_probe1_world_model,
)
from probe1_3d.trajectory_collector import Experiment01EpisodeBundle, bundle_to_hdf5_payload  # noqa: E402


def _make_bundle(ep_id: str, cfg: PhysicalContextSpec, t_steps: int = 22, seed: int = 1) -> Experiment01EpisodeBundle:
    rng = np.random.default_rng(seed)
    steps = []
    for t in range(t_steps):
        steps.append(
            Experiment01StepRecord(
                timestep=t,
                timestamp_s=float(t) * 0.05,
                joint_positions_rad=rng.normal(0.0, 0.1, (7,)).astype(np.float32),
                joint_velocities_rad_s=rng.normal(0.0, 0.1, (7,)).astype(np.float32),
                ee_pos_m=rng.normal(0.5, 0.03, (3,)).astype(np.float32),
                ee_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                ee_vel_m_s=rng.normal(0.0, 0.02, (3,)).astype(np.float32),
                obj_pos_m=rng.normal(0.5, 0.03, (3,)).astype(np.float32),
                obj_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                obj_lin_vel_m_s=rng.normal(0.0, 0.02, (3,)).astype(np.float32),
                obj_ang_vel_rad_s=rng.normal(0.0, 0.02, (3,)).astype(np.float32),
                action_type="ee_delta_pose_world_m_rad_per_10ms",
                action_values=rng.normal(0.0, 0.05, (7,)).astype(np.float32),
                action_duration_s=0.05,
                control_hz=100,
                task_stage="approach",
                operational_mode=0,
            )
        )
    return Experiment01EpisodeBundle(
        episode_id=ep_id,
        trajectory_id=f"traj_{ep_id}",
        simulation_version="5.1.0",
        environment_config_hash=cfg.config_hash(),
        random_seed=seed,
        physical_context=cfg,
        steps=tuple(steps),
        termination_reason="horizon_complete",
        success=True,
    )


def test_end_to_end_bundle_to_hdf5_to_adapter_and_subaction_modes(tmp_path: Path):
    ctx = PhysicalContextSpec(0.35, 0.4, 0.3, 0.01, 0.06, 0.01045, (0.001, -0.001))
    bundle = _make_bundle("ep_bundle_1", ctx)
    payload = bundle_to_hdf5_payload(bundle, group_id=ctx.config_hash())
    h5_path = tmp_path / "bundle_ep.h5"
    save_episode_hdf5(h5_path, payload)

    ep = load_hdf5_episode_for_probe1(h5_path, context_spec=ctx, require_context=True)
    assert ep.states_37d.shape == (22, 37)
    assert ep.actions.shape == (22, 7)
    assert ep.context_available is True

    # Test 5-substep 6D control_subactions selection modes
    sub_h5 = tmp_path / "sub_6d.h5"
    save_episode_hdf5(sub_h5, payload)
    with h5py.File(sub_h5, "a") as f:
        del f["observables"]["action_values"]
        del f["observables"]["control_subactions"]
        sub_5x6 = np.zeros((22, 5, 6), dtype=np.float32)
        sub_5x6[:, 0, :] = 1.0
        sub_5x6[:, 4, :] = 3.0
        f["observables"].create_dataset("control_subactions", data=sub_5x6)

    ep_first = load_hdf5_episode_for_probe1(sub_h5, subaction_mode="first")
    ep_last = load_hdf5_episode_for_probe1(sub_h5, subaction_mode="last")
    ep_sum = load_hdf5_episode_for_probe1(sub_h5, subaction_mode="sum")
    assert ep_first.actions.shape == (22, 6)
    assert np.allclose(ep_first.actions, 1.0)
    assert np.allclose(ep_last.actions, 3.0)
    assert np.allclose(ep_sum.actions, 4.0)


def test_adversarial_timing_misalignment_and_invalid_physical_context(tmp_path: Path):
    ctx = PhysicalContextSpec(0.35, 0.4, 0.3, 0.01, 0.06, 0.01045, (0.0, 0.0))
    payload = bundle_to_hdf5_payload(_make_bundle("ep_t", ctx), group_id=ctx.config_hash())
    h5_path = tmp_path / "bad_timing.h5"
    save_episode_hdf5(h5_path, payload)

    with h5py.File(h5_path, "a") as f:
        f.attrs["control_hz"] = 50  # breaks 100 Hz contract
    with pytest.raises(ValueError, match="rate mismatch"):
        load_hdf5_episode_for_probe1(h5_path)

    with pytest.raises(ValueError, match="hole_radius_m must exceed peg_radius_m"):
        PhysicalContextSpec(0.35, 0.4, 0.3, 0.02, 0.06, 0.01, (0.0, 0.0))


@pytest.mark.skipif(torch is None, reason="PyTorch not installed in lightweight CPU CI.")
def test_exact_resume_rejects_config_and_dataset_hash_mismatch_and_runs_e2e(tmp_path: Path):
    eps = []
    for i in range(6):
        ctx = PhysicalContextSpec(0.30 + 0.02 * i, 0.4, 0.3, 0.01, 0.06, 0.01045, (0.0005 * i, 0.0))
        b = _make_bundle(f"ep_{i}", ctx, t_steps=20, seed=10 + i)
        p = tmp_path / f"ep_{i}.h5"
        save_episode_hdf5(p, bundle_to_hdf5_payload(b, group_id=ctx.config_hash()))
        eps.append(load_hdf5_episode_for_probe1(p, context_spec=ctx, require_context=True))

    splits = split_episodes_by_config(eps, seed=3)
    tr_ds = build_causal_training_windows(splits["train"], history_len=3, horizon=4)
    va_ds = build_causal_training_windows(splits["val"], history_len=3, horizon=4)
    te_ds = build_causal_training_windows(splits["test"], history_len=3, horizon=4)

    cfg = Probe1ModelConfig(architecture="gru", obs_dim=37, action_dim=7, state_dim=37, context_dim=8, history_len=3, horizon=4, hidden_dim=16, num_layers=1)
    r1 = train_probe1_world_model(cfg, Probe1TrainingConfig(epochs=1, batch_size=4), tr_ds, va_ds, output_dir=tmp_path / "r1")

    wrong_cfg = Probe1ModelConfig(architecture="gru", obs_dim=37, action_dim=7, state_dim=37, context_dim=8, history_len=3, horizon=4, hidden_dim=32, num_layers=1)
    with pytest.raises(ValueError, match="config_sha256 mismatch"):
        train_probe1_world_model(wrong_cfg, Probe1TrainingConfig(epochs=2), tr_ds, va_ds, output_dir=tmp_path / "r_bad_cfg", resume_from=r1["last_ckpt"], exact_resume=True)

    with pytest.raises(ValueError, match="dataset_sha256 mismatch"):
        train_probe1_world_model(cfg, Probe1TrainingConfig(epochs=2), va_ds, te_ds, output_dir=tmp_path / "r_bad_ds", resume_from=r1["last_ckpt"], exact_resume=True)

    # Warm start (exact_resume=False) is explicitly allowed with different dataset and recorded as warm_start
    r_warm = train_probe1_world_model(cfg, Probe1TrainingConfig(epochs=1), va_ds, te_ds, output_dir=tmp_path / "r_warm", resume_from=r1["last_ckpt"], exact_resume=False)
    assert r_warm["manifest"]["resume_mode"] == "warm_start"

    norm_in = r1["normalizer"].transform_input(te_ds.inputs)
    pred = r1["normalizer"].inverse_transform_prediction(r1["model"].predict(norm_in))
    eval_out = evaluate_probe1_prediction(pred.predicted_states, pred.state_uncertainty_std, te_ds.target_states, horizons=(1, 3))
    assert "H=1" in eval_out["horizons"] and "H=3" in eval_out["horizons"]
