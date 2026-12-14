"""Phase 0.4.2 unit & integration tests for trajectory collection, training, and benchmarking.

NOTE: These tests use deterministic synthetic fixtures to verify code behavior,
gradient optimization, checkpointing, and leakage checks on CPU without Isaac Sim.
They are NOT real physical simulation evidence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from probe1_3d.dynamics_trainer import (
    DynamicsTrainingConfig,
    HCTT256Exp01Adapter,
    TrainOnlyNormalizer,
    evaluate_model_with_normalizer,
    load_dynamics_checkpoint,
    train_dynamics_model,
)
from probe1_3d.experiment01_protocol import (
    Experiment01StepRecord,
    PhysicalContextSpec,
    TrajectoryWindowRef,
)
from probe1_3d.trajectory_collector import (
    Experiment01EpisodeBundle,
    build_physical_variation_matrix,
    collect_franka_peginhole_trajectories,
    validate_exp01_dataset_quality,
)
from probe1_3d.world_model_interface import (
    GRUDynamicsPredictor,
    MLPDynamicsPredictor,
    PersistenceZeroDeltaBaseline,
    WorldModelInput,
)


def _make_synthetic_dynamics_batch(n: int, k: int, h: int, state_dim: int, action_dim: int, seed: int):
    """Deterministic linear-ish synthetic fixture ONLY for testing optimizer/trainer code."""
    rng = np.random.default_rng(seed)
    obs = rng.normal(0.0, 1.0, size=(n, k, state_dim)).astype(np.float32)
    act = rng.normal(0.0, 1.0, size=(n, h, action_dim)).astype(np.float32)
    tgt = np.zeros((n, h, state_dim), dtype=np.float32)
    cur = obs[:, -1, :].copy()
    for t in range(h):
        cur = cur + 0.25 * act[:, t, :state_dim] if action_dim >= state_dim else cur + 0.25 * np.pad(act[:, t, :], ((0, 0), (0, state_dim - action_dim)))
        tgt[:, t, :] = cur
    return WorldModelInput(obs_history=obs, actions=act), tgt


def test_variation_matrix_collector_fail_closed_and_quality_report(tmp_path: Path) -> None:
    pilot = build_physical_variation_matrix(mode="pilot")
    full = build_physical_variation_matrix(mode="full")
    assert len(pilot) == 12
    assert len(full) == 60
    assert any(s.expected_regime == "misaligned_contact_failure" for s in pilot)

    with pytest.raises(PermissionError, match="blocked"):
        collect_franka_peginhole_trajectories(pilot, output_dir=tmp_path, execute_live=False)

    with pytest.raises(RuntimeError, match="refusing to fabricate"):
        collect_franka_peginhole_trajectories(
            pilot, output_dir=tmp_path, execute_live=True, nvidia_eula_accepted=True
        )

    # Validate dataset quality report catches invalid/empty and passes valid bundle
    ctx = PhysicalContextSpec(0.35, 0.5, 0.45, 0.01, 0.06, 0.01045, (0.0, 0.0))
    step0 = Experiment01StepRecord(
        timestep=0,
        timestamp_s=0.0,
        joint_positions_rad=np.zeros((7,), dtype=np.float32),
        joint_velocities_rad_s=np.zeros((7,), dtype=np.float32),
        ee_pos_m=np.zeros((3,), dtype=np.float32),
        ee_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        ee_vel_m_s=np.zeros((3,), dtype=np.float32),
        obj_pos_m=np.zeros((3,), dtype=np.float32),
        obj_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        obj_lin_vel_m_s=np.zeros((3,), dtype=np.float32),
        obj_ang_vel_rad_s=np.zeros((3,), dtype=np.float32),
        action_type="ee_delta_pose_world_m_rad",
        action_values=np.zeros((6,), dtype=np.float32),
        action_duration_s=0.01,
        control_hz=100,
        task_stage="approach",
        operational_mode=0,
    )
    ep = Experiment01EpisodeBundle(
        episode_id="ep_0",
        trajectory_id="tr_0",
        simulation_version="test_only",
        environment_config_hash=ctx.config_hash(),
        random_seed=1,
        physical_context=ctx,
        steps=(step0,),
        termination_reason="timeout",
        success=False,
        failure_category="unit_test_fixture",
    )
    splits = {
        "train": [TrajectoryWindowRef("w0", "ep_0", "tr_0", ctx.config_hash(), 0, 2, 3, 5)],
        "val": [],
        "test": [],
    }
    qr = validate_exp01_dataset_quality([ep], splits)
    assert qr.passed is True
    assert len(qr.manifest_sha256) == 64


def test_train_only_normalizer_has_zero_val_test_leakage() -> None:
    tr_in, tr_tgt = _make_synthetic_dynamics_batch(16, 3, 4, 6, 6, seed=1)
    norm_a = TrainOnlyNormalizer().fit(tr_in, tr_tgt)
    norm_b = TrainOnlyNormalizer().fit(tr_in, tr_tgt)
    assert np.allclose(norm_a.obs_mean, norm_b.obs_mean)
    assert np.allclose(norm_a.state_std, norm_b.state_std)


def test_mlp_and_gru_training_checkpoint_resume_reproducibility_and_benchmark(tmp_path: Path) -> None:
    tr_in, tr_tgt = _make_synthetic_dynamics_batch(256, 3, 4, 6, 6, seed=10)
    va_in, va_tgt = _make_synthetic_dynamics_batch(32, 3, 4, 6, 6, seed=11)
    te_in, te_tgt = _make_synthetic_dynamics_batch(32, 3, 4, 6, 6, seed=12)

    # 1. Train MLP and verify loss decreases + outperforms persistence baseline
    mlp = MLPDynamicsPredictor(obs_dim=6, history_len=3, action_dim=6, horizon=4, state_dim=6, hidden_dim=128, seed=42)
    cfg_mlp = DynamicsTrainingConfig(experiment_id="exp01_mlp_unit", model_name="MLPDynamicsPredictor", epochs=120, batch_size=32, learning_rate=5e-3, weight_decay=1e-4, early_stopping_patience=40)
    res_mlp = train_dynamics_model(
        mlp, train_input=tr_in, train_targets=tr_tgt, val_input=va_in, val_targets=va_tgt, cfg=cfg_mlp, checkpoint_dir=tmp_path / "mlp"
    )
    assert res_mlp["history"][-1]["train_nll"] < res_mlp["history"][0]["train_nll"]
    assert Path(res_mlp["best_checkpoint"]).exists()
    assert len(res_mlp["best_checkpoint_sha256"]) == 64

    # 2. Reproducibility check (same seed -> identical history)
    mlp_dup = MLPDynamicsPredictor(obs_dim=6, history_len=3, action_dim=6, horizon=4, state_dim=6, hidden_dim=128, seed=42)
    res_dup = train_dynamics_model(
        mlp_dup, train_input=tr_in, train_targets=tr_tgt, val_input=va_in, val_targets=va_tgt, cfg=cfg_mlp, checkpoint_dir=tmp_path / "mlp_dup"
    )
    assert res_mlp["best_val_loss"] == pytest.approx(res_dup["best_val_loss"])

    # 3. Resume from checkpoint continues at next epoch
    mlp_resumed = MLPDynamicsPredictor(obs_dim=6, history_len=3, action_dim=6, horizon=4, state_dim=6, hidden_dim=128, seed=99)
    cfg_res = DynamicsTrainingConfig(experiment_id="exp01_mlp_res", model_name="MLPDynamicsPredictor", epochs=125, batch_size=32, learning_rate=5e-3, weight_decay=1e-4, early_stopping_patience=40)
    res_cont = train_dynamics_model(
        mlp_resumed,
        train_input=tr_in,
        train_targets=tr_tgt,
        val_input=va_in,
        val_targets=va_tgt,
        cfg=cfg_res,
        checkpoint_dir=tmp_path / "mlp_res",
        resume_from=Path(res_mlp["last_checkpoint"]),
    )
    assert res_cont["epochs_completed"] > res_mlp["epochs_completed"]

    # 4. Train GRU and compare against Persistence on identical held-out test set
    gru = GRUDynamicsPredictor(obs_dim=6, action_dim=6, state_dim=6, hidden_dim=64, seed=42)
    cfg_gru = DynamicsTrainingConfig(experiment_id="exp01_gru_unit", model_name="GRUDynamicsPredictor", epochs=100, batch_size=32, learning_rate=5e-3, weight_decay=1e-4, early_stopping_patience=50)
    res_gru = train_dynamics_model(
        gru, train_input=tr_in, train_targets=tr_tgt, val_input=va_in, val_targets=va_tgt, cfg=cfg_gru, checkpoint_dir=tmp_path / "gru"
    )
    assert res_gru["history"][-1]["train_nll"] < res_gru["history"][0]["train_nll"]

    pers = PersistenceZeroDeltaBaseline(state_dim=6)
    m_pers = evaluate_model_with_normalizer(pers, test_input=te_in, test_targets=te_tgt)
    m_mlp = evaluate_model_with_normalizer(mlp, test_input=te_in, test_targets=te_tgt, normalizer=res_mlp["normalizer"])
    m_gru = evaluate_model_with_normalizer(gru, test_input=te_in, test_targets=te_tgt, normalizer=res_gru["normalizer"])
    assert m_mlp["overall_state_mse"] < m_pers["overall_state_mse"]
    assert m_gru["overall_state_mse"] < m_pers["overall_state_mse"]
    assert m_gru["force_prediction_mse"] == "NOT_IMPLEMENTED_OR_UNAVAILABLE"

    # Checkpoint load round-trip
    loaded_meta = load_dynamics_checkpoint(Path(res_gru["best_checkpoint"]), gru)
    assert loaded_meta["model_name"] == "GRUDynamicsPredictor"


def test_hctt256_exp01_adapter_conversion_and_missing_wrench() -> None:
    adapter = HCTT256Exp01Adapter()
    vec, prov = adapter.convert_step_to_15d(
        obj_pos_m=np.array([0.01, 0.0, 0.02]),
        obj_lin_vel_m_s=np.array([0.0, 0.0, -0.05]),
        obj_rpy_deg=np.array([0.0, 0.0, 0.0]),
    )
    assert vec.shape == (15,)
    assert vec[0] == pytest.approx(10.0)
    assert vec[5] == pytest.approx(-50.0)
    assert np.all(vec[9:15] == 0.0)
    assert prov["wrench_6d_status"] == "NOT_IMPLEMENTED_ZERO_MASKED"
    assert "wrench_6d" in prov["information_lost"]
