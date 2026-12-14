"""Phase 0.4.1 unit & integration tests for PROBE-1 World Model & Experiment 01."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from probe1_3d.experiment01_protocol import (
    EXP01_SCHEMA_VERSION,
    Experiment01Manifest,
    Experiment01StepRecord,
    PhysicalContextSpec,
    TrajectoryWindowRef,
    build_leakage_free_exp01_splits,
    evaluate_world_model_predictions,
    validate_no_split_or_temporal_leakage,
)
from probe1_3d.world_model_interface import (
    GRUDynamicsPredictor,
    HCTT256BaselineWrapper,
    MLPDynamicsPredictor,
    PersistenceZeroDeltaBaseline,
    WorldModelInput,
    WorldModelPrediction,
)


def test_schema_units_missing_sensors_and_nonfinite_rejection() -> None:
    ctx = PhysicalContextSpec(
        object_mass_kg=0.350,
        static_friction=0.50,
        dynamic_friction=0.45,
        peg_radius_m=0.010,
        peg_length_m=0.060,
        hole_radius_m=0.01045,
        initial_alignment_offset_m=(0.001, -0.001),
    )
    assert len(ctx.config_hash()) == 64

    step = Experiment01StepRecord(
        timestep=0,
        timestamp_s=0.0,
        joint_positions_rad=np.zeros((7,), dtype=np.float32),
        joint_velocities_rad_s=np.zeros((7,), dtype=np.float32),
        ee_pos_m=np.array([0.5, 0.0, 0.12], dtype=np.float32),
        ee_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        ee_vel_m_s=np.zeros((3,), dtype=np.float32),
        obj_pos_m=np.array([0.5, 0.0, 0.12], dtype=np.float32),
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
    assert step.wrench_6d is None
    assert step.tactile_forces is None
    assert step.sensor_availability["wrench_6d"] == "NOT_IMPLEMENTED"

    with pytest.raises(ValueError, match="finite"):
        Experiment01StepRecord(
            timestep=0,
            timestamp_s=0.0,
            joint_positions_rad=np.full((7,), np.nan, dtype=np.float32),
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


def test_leakage_free_splits_and_future_label_leakage_detection() -> None:
    # Future-label leakage inside window
    with pytest.raises(ValueError, match="Future-label leakage"):
        TrajectoryWindowRef(
            window_id="w_bad",
            episode_id="ep1",
            trajectory_id="tr1",
            environment_config_hash="cfg_a",
            obs_start_step=0,
            obs_end_step=4,
            pred_start_step=4,
            pred_end_step=9,
        )

    # Future observation timestamp leakage in WorldModelInput
    with pytest.raises(ValueError, match="Future observation leakage"):
        WorldModelInput(
            obs_history=np.zeros((2, 4, 10), dtype=np.float32),
            actions=np.zeros((2, 5, 6), dtype=np.float32),
            obs_timestamps_s=np.array([[0.0, 0.05, 0.10, 0.20], [0.0, 0.05, 0.10, 0.15]]),
            action_timestamps_s=np.array([[0.15, 0.20, 0.25, 0.30, 0.35], [0.15, 0.20, 0.25, 0.30, 0.35]]),
        )

    w_train = TrajectoryWindowRef("w1", "ep1", "tr1", "cfg_train", 0, 3, 4, 8)
    w_val = TrajectoryWindowRef("w2", "ep2", "tr2", "cfg_val", 0, 3, 4, 8)
    w_test = TrajectoryWindowRef("w3", "ep3", "tr3", "cfg_test", 0, 3, 4, 8)
    splits = build_leakage_free_exp01_splits(
        [w_train, w_val, w_test],
        held_out_test_configs={"cfg_test"},
        val_configs={"cfg_val"},
    )
    assert len(splits["train"]) == 1 and len(splits["val"]) == 1 and len(splits["test"]) == 1

    # Physical config leakage across splits rejected
    w_leak = TrajectoryWindowRef("w4", "ep4", "tr4", "cfg_train", 0, 3, 4, 8)
    with pytest.raises(ValueError, match="Physical configuration leakage"):
        validate_no_split_or_temporal_leakage({"train": [w_train], "test": [w_leak]})


def test_baselines_io_shapes_uncertainty_evaluation_and_reproducibility() -> None:
    b, k, obs_dim = 4, 3, 14
    h, action_dim, state_dim, ctx_dim = 5, 6, 14, 4
    rng = np.random.default_rng(3402026)
    batch = WorldModelInput(
        obs_history=rng.normal(size=(b, k, obs_dim)).astype(np.float32),
        actions=rng.normal(size=(b, h, action_dim)).astype(np.float32),
        context=rng.normal(size=(b, ctx_dim)).astype(np.float32),
    )
    targets = rng.normal(size=(b, h, state_dim)).astype(np.float32)

    # 1. Persistence baseline
    pers = PersistenceZeroDeltaBaseline(state_dim=state_dim)
    pred_pers = pers.predict(batch)
    assert pred_pers.predicted_states.shape == (b, h, state_dim)
    m_pers = evaluate_world_model_predictions(pred_pers, targets)
    assert m_pers["horizon"] == h
    assert len(m_pers["per_horizon_mse"]) == h
    assert m_pers["force_prediction_mse"] == "NOT_IMPLEMENTED_OR_UNAVAILABLE"

    # 2. MLP baseline + reproducibility
    torch.manual_seed(42)
    mlp = MLPDynamicsPredictor(
        obs_dim=obs_dim, history_len=k, action_dim=action_dim, horizon=h, state_dim=state_dim, context_dim=ctx_dim
    )
    pred_mlp_1 = mlp.predict(batch)
    pred_mlp_2 = mlp.predict(batch)
    assert np.allclose(pred_mlp_1.predicted_states, pred_mlp_2.predicted_states)
    assert (pred_mlp_1.state_uncertainty_std > 0.0).all()
    m_mlp = evaluate_world_model_predictions(pred_mlp_1, targets)
    assert np.isfinite(m_mlp["gaussian_nll"])

    # 3. GRU baseline
    torch.manual_seed(42)
    gru = GRUDynamicsPredictor(obs_dim=obs_dim, action_dim=action_dim, state_dim=state_dim, context_dim=ctx_dim)
    pred_gru = gru.predict(batch)
    assert pred_gru.predicted_states.shape == (b, h, state_dim)
    assert (pred_gru.state_uncertainty_std > 0.0).all()

    # 4. HCTT-256 wrapper fails closed without frozen checkpoint
    with pytest.raises(NotImplementedError):
        HCTT256BaselineWrapper().predict(batch)

    # Uncertainty validation rejects non-positive std
    with pytest.raises(ValueError, match="strictly positive"):
        WorldModelPrediction(
            predicted_states=np.zeros((2, 5, 14), dtype=np.float32),
            state_uncertainty_std=np.zeros((2, 5, 14), dtype=np.float32),
        )

    manifest = Experiment01Manifest(
        experiment_id="probe1_exp01_franka_dynamics",
        model_name="GRUDynamicsPredictor",
        dataset_version=EXP01_SCHEMA_VERSION,
        dataset_manifest_sha256="a" * 64,
        split_counts={"train": 1, "val": 1, "test": 1},
        random_seed=3402026,
        software_versions={"python": "3.12.10", "torch": torch.__version__},
        training_params={"lr": 1e-4},
        evaluation_params={"horizon": h},
    )
    assert manifest.experiment_id == "probe1_exp01_franka_dynamics"
