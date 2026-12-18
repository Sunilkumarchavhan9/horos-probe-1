"""Unit tests for PROBE-1 EXP-001 baselines, evaluation entrypoint, config, and online context adaptation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "Research-003" / "src"
SCRIPTS_DIR = REPO_ROOT / "Research-003" / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluate_probe1_world_model as eval_cli  # noqa: E402
import modal_train_app as train_cli  # noqa: E402
from probe1_3d.data_storage import save_episode_hdf5  # noqa: E402
from probe1_3d.experiment01_protocol import (  # noqa: E402
    EXP01_SCHEMA_VERSION,
    Experiment01StepRecord,
    PhysicalContextSpec,
)
from probe1_3d.probe1_context_adaptation import AdaptationConfig, OnlineContextAdapter  # noqa: E402
from probe1_3d.probe1_evaluation import (  # noqa: E402
    SimpleLinearDynamicsBaseline,
    compute_uncertainty_calibration,
    evaluate_predictions_full,
    predict_persistence_baseline,
)
from probe1_3d.probe1_pytorch_world_model import Probe1ModelConfig  # noqa: E402
from probe1_3d.probe1_training_pipeline import Probe1TrainingConfig  # noqa: E402
from probe1_3d.trajectory_collector import Experiment01EpisodeBundle, bundle_to_hdf5_payload  # noqa: E402


def _make_synthetic_h5_dataset(dataset_dir: Path, *, num_configs: int = 4, steps_per_ep: int = 24) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for cfg_idx in range(num_configs):
        ctx = PhysicalContextSpec(
            object_mass_kg=0.30 + 0.05 * cfg_idx,
            static_friction=0.40 + 0.05 * cfg_idx,
            dynamic_friction=0.35 + 0.05 * cfg_idx,
            peg_radius_m=0.010,
            peg_length_m=0.060,
            hole_radius_m=0.0105,
            initial_alignment_offset_m=(0.001 * cfg_idx, -0.001 * cfg_idx),
        )
        steps: List[Experiment01StepRecord] = []
        q = np.zeros(7, dtype=np.float32)
        for t in range(steps_per_ep):
            act = np.full(7, 0.01 * (t + 1), dtype=np.float32)
            q_next = q + 0.1 * (act - q) + rng.normal(0.0, 1e-4, size=7).astype(np.float32)
            steps.append(
                Experiment01StepRecord(
                    timestep=t,
                    timestamp_s=float((t + 1) * 0.05),
                    joint_positions_rad=q_next,
                    joint_velocities_rad_s=((q_next - q) / 0.05).astype(np.float32),
                    ee_pos_m=np.array([0.5, 0.0, 0.2 - 0.002 * t], dtype=np.float32),
                    ee_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    ee_vel_m_s=np.array([0.0, 0.0, -0.04], dtype=np.float32),
                    obj_pos_m=np.array([0.5 + 0.001 * cfg_idx, 0.0, 0.1 - 0.002 * t], dtype=np.float32),
                    obj_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    obj_lin_vel_m_s=np.array([0.0, 0.0, -0.04], dtype=np.float32),
                    obj_ang_vel_rad_s=np.zeros(3, dtype=np.float32),
                    action_type="joint_pos_target_rad",
                    action_values=act,
                    action_duration_s=0.05,
                    control_hz=20,
                    task_stage="approach" if t < 12 else "contact",
                    operational_mode=0 if t < 12 else 2,
                    joint_efforts_nm=None,
                    contact_net_force_n=np.array([0.0, 0.0, 1.5 if t >= 12 else 0.0], dtype=np.float32),
                    wrench_6d=None,
                    tactile_forces=None,
                    sensor_availability={"contact_net_force_n": "AVAILABLE"},
                )
            )
            q = q_next
        bundle = Experiment01EpisodeBundle(
            episode_id=f"ep_{cfg_idx:03d}",
            trajectory_id=f"traj_{cfg_idx:03d}",
            simulation_version="synthetic_unit_test",
            environment_config_hash=ctx.config_hash(),
            random_seed=100 + cfg_idx,
            physical_context=ctx,
            steps=tuple(steps),
            termination_reason="inserted" if cfg_idx % 2 == 0 else "timeout",
            success=(cfg_idx % 2 == 0),
            failure_category=None if cfg_idx % 2 == 0 else "jamming",
            recovery_outcome=None,
        )
        payload = bundle_to_hdf5_payload(bundle, group_id=ctx.config_hash())
        save_episode_hdf5(dataset_dir / f"ep_{cfg_idx:03d}.h5", payload)


def test_exp001_config_file_validates() -> None:
    cfg_path = REPO_ROOT / "Research-003" / "configs" / "probe1_exp001_baseline.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    m_cfg = Probe1ModelConfig(**cfg["model"])
    t_cfg = Probe1TrainingConfig(**cfg["training"])
    assert m_cfg.obs_dim == 37
    assert m_cfg.state_dim == 37
    assert t_cfg.epochs == 25


@pytest.mark.skipif(torch is None, reason="PyTorch not installed in lightweight CPU CI.")
def test_end_to_end_training_and_baseline_evaluation_cli(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "episodes"
    train_out = tmp_path / "train_out"
    eval_out = tmp_path / "evaluation_report.json"
    _make_synthetic_h5_dataset(dataset_dir, num_configs=6, steps_per_ep=24)

    m_cfg = Probe1ModelConfig(
        architecture="gru",
        obs_dim=37,
        action_dim=7,
        state_dim=37,
        context_dim=8,
        history_len=6,
        horizon=6,
        hidden_dim=32,
        num_layers=1,
    )
    t_cfg = Probe1TrainingConfig(epochs=2, batch_size=4, lr=1e-3)
    train_res = train_cli.run_local_training_from_hdf5(
        dataset_dir=dataset_dir,
        output_dir=train_out,
        model_cfg=m_cfg,
        train_cfg=t_cfg,
    )
    assert train_res["status"] == "TRAINING_COMPLETE"
    best_ckpt = Path(train_res["best_ckpt"])
    assert best_ckpt.exists()

    rc = eval_cli.main(
        [
            "--dataset-dir",
            str(dataset_dir),
            "--checkpoint",
            str(best_ckpt),
            "--output",
            str(eval_out),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    report = json.loads(eval_out.read_text(encoding="utf-8"))
    assert report["experiment_id"] == "PROBE-1-EXP-001"
    for split_name in ("train", "validation", "test"):
        sp = report["splits"][split_name]
        assert sp["num_windows"] > 0
        assert "persistence" in sp["baselines"]
        assert "simple_linear" in sp["baselines"]
        assert "probe1_world_model" in sp["baselines"]
        p1 = sp["baselines"]["probe1_world_model"]
        assert "H=1" in p1["horizons"]
        assert "calibration_error" in p1["calibration"]
        assert "available" in p1["contact_prediction"]
        assert "available" in p1["risk_prediction"]
        assert len(p1["per_config_generalization"]) >= 1

    # Direct check of contact-mode accuracy, conditional risk F1, and calibration
    pred_m = np.zeros((4, 3, 37), dtype=np.float32)
    pred_m[:, :, 17] = 1.0
    pred_m[:, :, 27] = 1.0
    pred_s = np.ones((4, 3, 37), dtype=np.float32)
    tgt_m = np.zeros((4, 3, 37), dtype=np.float32)
    tgt_m[:, :, 17] = 1.0
    tgt_m[:, :, 27] = 1.0
    mode_logits = np.array([[[0.1, 0.9]] * 3] * 4, dtype=np.float32)
    tgt_modes = np.ones((4, 3), dtype=np.int64)
    risk_probs = np.array([[0.9], [0.8], [0.1], [0.2]], dtype=np.float32)
    tgt_risk = np.array([[1.0], [1.0], [0.0], [0.0]], dtype=np.float32)
    full_m = evaluate_predictions_full(
        pred_mean=pred_m,
        pred_std=pred_s,
        target=tgt_m,
        horizons=(1, 3),
        pred_mode_logits=mode_logits,
        target_modes=tgt_modes,
        pred_risk_probs=risk_probs,
        target_risk=tgt_risk,
    )
    assert full_m["contact_prediction"]["available"] is True
    assert full_m["contact_prediction"]["contact_mode_accuracy"] == pytest.approx(1.0)
    assert full_m["risk_prediction"]["available"] is True
    assert full_m["risk_prediction"]["f1"] == pytest.approx(1.0)


@pytest.mark.skipif(torch is None, reason="PyTorch not installed in lightweight CPU CI.")
def test_online_context_adapter_preserves_weights_and_bounds_context(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "episodes"
    train_out = tmp_path / "train_out"
    _make_synthetic_h5_dataset(dataset_dir, num_configs=4, steps_per_ep=20)

    m_cfg = Probe1ModelConfig(
        architecture="gru",
        obs_dim=37,
        action_dim=7,
        state_dim=37,
        context_dim=8,
        history_len=4,
        horizon=4,
        hidden_dim=32,
        num_layers=1,
    )
    t_cfg = Probe1TrainingConfig(epochs=2, batch_size=4, lr=1e-3)
    train_res = train_cli.run_local_training_from_hdf5(
        dataset_dir=dataset_dir,
        output_dir=train_out,
        model_cfg=m_cfg,
        train_cfg=t_cfg,
    )
    from probe1_3d.probe1_evaluation import load_probe1_checkpoint

    model, normalizer, _ = load_probe1_checkpoint(Path(train_res["best_ckpt"]), device="cpu")
    weights_before = {k: v.clone() for k, v in model.state_dict().items()}

    adapter = OnlineContextAdapter(
        model,
        normalizer,
        config=AdaptationConfig(mismatch_mse_threshold=0.0, max_context_delta_norm=0.5),
    )
    obs = np.zeros((1, 4, 37), dtype=np.float32)
    act = np.zeros((1, 4, 7), dtype=np.float32)
    tgt = np.ones((1, 4, 37), dtype=np.float32) * 0.5
    ctx = np.zeros((1, 8), dtype=np.float32)
    cands = np.ones((3, 4, 7), dtype=np.float32) * 0.02

    out = adapter.adapt_and_reevaluate(
        obs_seq=obs,
        action_seq=act,
        observed_target=tgt,
        initial_context=ctx,
        candidate_actions=cands,
    )
    assert out["log"]["mismatch_detected"] is True
    assert out["log"]["delta_context_norm"] <= 0.5 + 1e-5
    assert out["candidate_predictions"].shape == (3, 4, 37)
    assert len(adapter.adaptation_logs) == 1

    # Model weights must remain completely frozen and bitwise identical
    for k, v in model.state_dict().items():
        assert torch.equal(v, weights_before[k])


def test_dataset_acceptance_gate_manifest_and_frozen_manifest_hash(tmp_path: Path) -> None:
    import validate_probe1_dataset as val_cli
    from probe1_3d.phase03g_qualification import write_detached_sha256_manifest
    from probe1_3d.probe1_pytorch_world_model import Probe1PyTorchWorldModel

    # 1. Verify frozen baseline manifest matches Probe1ModelConfig & parameter count
    exp_manifest = json.loads(
        (REPO_ROOT / "Research-003" / "configs" / "PROBE1_EXP001_EXPERIMENT_MANIFEST.json").read_text(encoding="utf-8")
    )
    baseline_cfg = Probe1ModelConfig(
        **json.loads((REPO_ROOT / "Research-003" / "configs" / "probe1_exp001_baseline.json").read_text(encoding="utf-8"))["model"]
    )
    assert exp_manifest["frozen_baseline"]["model_config_sha256"] == baseline_cfg.config_sha256()
    if torch is not None:
        assert exp_manifest["frozen_baseline"]["parameter_count"] == sum(
            p.numel() for p in Probe1PyTorchWorldModel(baseline_cfg).parameters()
        )

    # 2. Verify validate_dataset_directory with require_manifest=True
    ep_dir = tmp_path / "episodes"
    _make_synthetic_h5_dataset(ep_dir, num_configs=4, steps_per_ep=20)
    manifest_path = tmp_path / "collection_manifest.json"
    sidecar_path = tmp_path / "collection_manifest.manifest.json"
    manifest_obj = {
        "quality_report": {"passed": True},
        "config_verifications": [{"episode_id": f"ep_{i:03d}", "verified": True} for i in range(4)],
        "episodes": [
            {"episode_id": f"ep_{i:03d}", "termination_reason": "inserted", "episode_outcome": "success"}
            for i in range(4)
        ],
    }
    manifest_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    write_detached_sha256_manifest(report_path=manifest_path, manifest_path=sidecar_path)

    ok_res = val_cli.validate_dataset_directory(
        ep_dir, require_context=False, require_manifest=True, manifest_path=manifest_path
    )
    assert ok_res["valid"] is True, ok_res["errors"]
    assert ok_res["manifest_audit"]["sha256_verified"] is True
    assert ok_res["manifest_audit"]["provenance_verified"] is True

    # Unverified provenance -> BLOCKED
    manifest_obj["config_verifications"][0]["verified"] = False
    manifest_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    write_detached_sha256_manifest(report_path=manifest_path, manifest_path=sidecar_path)
    bad_res = val_cli.validate_dataset_directory(
        ep_dir, require_context=False, require_manifest=True, manifest_path=manifest_path
    )
    assert bad_res["valid"] is False
    assert any("manifest_provenance" in e for e in bad_res["errors"])
