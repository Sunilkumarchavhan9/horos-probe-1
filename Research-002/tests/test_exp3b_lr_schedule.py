"""Unit tests for Experiment 3B conservative learning-rate schedule, LR logging, and scoped auth."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from world_model_vnext.contracts import ContractViolationError, HCTTArchitectureConfig
from world_model_vnext.runner import TrainingAuthorizationError
from world_model_vnext.scoped_training_auth_v2 import (
    APPROVED_STATUS,
    SCOPED_EXP3A_AUTHORIZATION_ID,
    SCOPED_EXP3B_AUTHORIZATION_ID,
    SCOPED_V2_ENTRY_POINT,
    compute_v2_integrity_sha256,
    compute_v2_spec_sha256,
    generate_pending_authorization_exp3b,
    verify_scoped_training_authorization_exp3a,
    verify_scoped_training_authorization_v2,
)
from world_model_vnext.trainer import HCTTExperimentTrainer, HCTTTrainingConfig


REPO_ROOT = Path(__file__).resolve().parents[2]
EXP3B_CFG_PATH = (
    REPO_ROOT
    / "Research-002"
    / "experiments"
    / "hctt256_fourth_training"
    / "design"
    / "exp3b_frozen_config.json"
)
EXP3A_CFG_PATH = (
    REPO_ROOT
    / "Research-002"
    / "experiments"
    / "hctt256_third_training"
    / "design"
    / "hctt256_exp3a_training_config_frozen_v2.json"
)


def test_exp3b_config_and_schedule_values():
    cfg = HCTTTrainingConfig.from_json(EXP3B_CFG_PATH)
    assert cfg.experiment_id == "hctt256_stage3_exp3b_conservative_lr_v1"
    assert cfg.initial_learning_rate == pytest.approx(3e-5)
    assert cfg.learning_rate == pytest.approx(5e-5)
    assert cfg.min_learning_rate == pytest.approx(5e-6)
    assert cfg.warmup_epochs == 5
    assert cfg.epochs == 40
    assert cfg.weight_decay == pytest.approx(0.01)
    assert cfg.grad_clip_norm == pytest.approx(1.0)
    assert cfg.early_stopping_patience == 8
    assert cfg.batch_size == 32
    assert cfg.seed == 3402026

    # Verify Exp 3A config_sha256 is completely unchanged
    cfg3a = HCTTTrainingConfig.from_json(EXP3A_CFG_PATH)
    tr3a = HCTTExperimentTrainer(cfg3a, arch_config=HCTTArchitectureConfig())
    assert tr3a.config_sha256 == "a7561aaea5c9e954a444ae1e2a3baad53a22545c0d238930c9f2eb7102efb7b5"


def test_exp3b_invalid_lr_bounds_fail_closed():
    base = HCTTTrainingConfig.from_json(EXP3B_CFG_PATH).to_dict()
    base.pop("objective_v2_config", None)
    base.pop("normalization_config", None)
    base.pop("objective_version", None)
    base.pop("task_sampling_strategy", None)
    base.pop("parent_checkpoint_sha256", None)

    with pytest.raises(ContractViolationError, match="initial_learning_rate"):
        HCTTTrainingConfig(
            experiment_id="exp3b_bad_init_zero",
            output_dir="Research-002/experiments/hctt256_fourth_training/runs/tmp",
            checkpoint_dir="Research-002/experiments/hctt256_fourth_training/checkpoints/tmp",
            learning_rate=5e-5,
            min_learning_rate=5e-6,
            initial_learning_rate=0.0,
        )

    with pytest.raises(ContractViolationError, match="initial_learning_rate"):
        HCTTTrainingConfig(
            experiment_id="exp3b_bad_init_above_peak",
            output_dir="Research-002/experiments/hctt256_fourth_training/runs/tmp",
            checkpoint_dir="Research-002/experiments/hctt256_fourth_training/checkpoints/tmp",
            learning_rate=5e-5,
            min_learning_rate=5e-6,
            initial_learning_rate=6e-5,
        )

    with pytest.raises(ContractViolationError, match="min_learning_rate"):
        HCTTTrainingConfig(
            experiment_id="exp3b_bad_min_above_peak",
            output_dir="Research-002/experiments/hctt256_fourth_training/runs/tmp",
            checkpoint_dir="Research-002/experiments/hctt256_fourth_training/checkpoints/tmp",
            learning_rate=5e-5,
            min_learning_rate=6e-5,
            initial_learning_rate=3e-5,
        )


def test_exp3b_scheduler_warmup_peak_and_cosine_decay():
    cfg = HCTTTrainingConfig.from_json(EXP3B_CFG_PATH)
    tr = HCTTExperimentTrainer(cfg, arch_config=HCTTArchitectureConfig())

    assert len(tr.optimizer.param_groups) == 1
    assert tr.optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.01)

    epoch_lrs = []
    for _epoch in range(cfg.epochs):
        lr_during_epoch = float(tr.optimizer.param_groups[0]["lr"])
        epoch_lrs.append(lr_during_epoch)
        tr.optimizer.step()
        tr.scheduler.step()

    # 1. Epoch 1 uses configured initial_learning_rate (3e-5)
    assert epoch_lrs[0] == pytest.approx(3e-5, rel=1e-6)
    # 2. Warmup increases monotonically through epoch 6 peak (5e-5)
    assert epoch_lrs[1] == pytest.approx(3.4e-5, rel=1e-6)
    assert epoch_lrs[2] == pytest.approx(3.8e-5, rel=1e-6)
    assert epoch_lrs[3] == pytest.approx(4.2e-5, rel=1e-6)
    assert epoch_lrs[4] == pytest.approx(4.6e-5, rel=1e-6)
    assert epoch_lrs[5] == pytest.approx(5.0e-5, rel=1e-6)

    # 3. Post-warmup cosine decay strictly decreases from epoch 6 to epoch 40
    for i in range(5, len(epoch_lrs) - 1):
        assert epoch_lrs[i] >= epoch_lrs[i + 1]

    # 4 & 5. Bounds respected at every single epoch
    assert max(epoch_lrs) <= 5e-5 + 1e-12
    assert min(epoch_lrs) >= 5e-6 - 1e-12


def test_trainer_lr_logging_matches_actual_optimizer_lr_during_step(tmp_path: Path):
    """Proves lr_used_this_epoch matches actual optimizer LR during training steps (no 1-epoch offset)."""
    from dataclasses import replace

    cfg = HCTTTrainingConfig.from_json(EXP3B_CFG_PATH)
    cfg = replace(
        cfg,
        epochs=4,
        warmup_epochs=2,
        output_dir=str(tmp_path / "runs"),
        checkpoint_dir=str(tmp_path / "ckpts"),
    )
    tr = HCTTExperimentTrainer(cfg, arch_config=HCTTArchitectureConfig())

    observed_step_lrs = []
    orig_step = tr.optimizer.step

    def _spy_step(*args, **kwargs):
        observed_step_lrs.append(float(tr.optimizer.param_groups[0]["lr"]))
        return orig_step(*args, **kwargs)

    # Tiny synthetic dataset/batch mock so train() runs 4 epochs with 1 batch/epoch
    fake_batch = {
        "task": "compliant_prelift",
        "sample_ids": ["ep_0001"],
        "anchor_steps": torch.tensor([10], dtype=torch.long),
        "hist_states": torch.zeros((1, 10, 23), dtype=torch.float32),
        "hist_prev_actions": torch.zeros((1, 10, 5), dtype=torch.float32),
        "hist_wrenches": torch.zeros((1, 10, 6), dtype=torch.float32),
        "hist_mask": torch.ones((1, 10), dtype=torch.float32),
        "future_actions": torch.zeros((1, 20, 5), dtype=torch.float32),
        "target_next_states": torch.zeros((1, 20, 23), dtype=torch.float32),
        "target_next_wrenches": torch.zeros((1, 20, 6), dtype=torch.float32),
        "future_mask": torch.ones((1, 20), dtype=torch.float32),
    }

    class _FakeDS:
        episodes = []

        def iter_homogeneous_batches(self, **kwargs):
            return [fake_batch]

    class _FakeAudit:
        def get_batch_targets(self, *args, **kwargs):
            return {
                "future_mode_targets": torch.zeros((1, 20), dtype=torch.long),
                "friction_target": torch.tensor([0.5], dtype=torch.float32),
                "mass_target": torch.tensor([0.5], dtype=torch.float32),
            }

    fake_fp = {"train_split_sha256": cfg.expected_train_split_sha256, "val_split_sha256": cfg.expected_val_split_sha256}
    fake_loss = {
        "loss_total": torch.tensor(1.0, requires_grad=True),
    }

    with (
        patch.object(tr, "assert_training_authorized", return_value=None),
        patch.object(tr, "load_verified_datasets", return_value=(_FakeDS(), _FakeDS(), _FakeAudit(), fake_fp)),
        patch.object(tr, "prepare_v2_statistics", return_value=None),
        patch.object(tr, "initialize_from_parent_checkpoint", return_value="a" * 64),
        patch("world_model_vnext.trainer.interleave_task_batches", return_value=[fake_batch]),
        patch.object(tr, "_compute_losses", return_value=fake_loss),
        patch.object(tr, "save_checkpoint", return_value=tmp_path / "ckpt.pt"),
        patch.object(tr, "_evaluate_best_checkpoint_on_val", return_value={"selected_checkpoint_epoch": 1, "best_val_loss": 1.0, "val_evaluation": {}}),
        patch.object(tr.optimizer, "step", side_effect=_spy_step),
    ):
        report = tr.train(initialize_from=tmp_path / "dummy_parent.pt")

    hist = report["history"]
    assert len(hist) == 4
    assert len(observed_step_lrs) == 8
    for idx, entry in enumerate(hist):
        assert entry["epoch"] == idx + 1
        assert entry["lr"] == pytest.approx(observed_step_lrs[idx * 2], rel=1e-9)
        assert entry["lr_used_this_epoch"] == pytest.approx(observed_step_lrs[idx * 2], rel=1e-9)
        assert entry["lr_used_this_epoch"] == pytest.approx(observed_step_lrs[idx * 2 + 1], rel=1e-9)
        if idx + 1 < len(hist):
            assert entry["lr_for_next_epoch"] == pytest.approx(hist[idx + 1]["lr_used_this_epoch"], rel=1e-9)
        assert entry["optimizer_type"] == "AdamW"
        assert entry["weight_decay"] == pytest.approx(0.01)
        assert entry["num_param_groups"] == 1
        assert entry["optimizer_state_reused"] is False
        assert entry["config_sha256"] == tr.config_sha256

    # Epoch 1 must match initial_learning_rate (3e-5), Epoch 2 intermediate warmup (4e-5), Epoch 3 peak (5e-5)
    assert hist[0]["lr_used_this_epoch"] == pytest.approx(3e-5, rel=1e-6)
    assert hist[1]["lr_used_this_epoch"] == pytest.approx(4e-5, rel=1e-6)
    assert hist[2]["lr_used_this_epoch"] == pytest.approx(5e-5, rel=1e-6)


def test_exp3b_scoped_authorization_and_cross_mode_isolation(tmp_path: Path):
    cfg = HCTTTrainingConfig.from_json(EXP3B_CFG_PATH)
    tr = HCTTExperimentTrainer(cfg, arch_config=HCTTArchitectureConfig())
    now = datetime.now(timezone.utc)

    pend_p = tmp_path / "exp3b.pending.json"
    art = generate_pending_authorization_exp3b(
        candidate_config_sha256=cfg.candidate_config_sha256 or "",
        resolved_runtime_config_sha256=tr.config_sha256,
        objective_v2_sha256=tr.objective_sha256,
        created_at_utc=now - timedelta(hours=1),
        output_path=pend_p,
    )
    assert art["authorization_id"] == SCOPED_EXP3B_AUTHORIZATION_ID
    assert art["approval_status"] == "PENDING_HUMAN_APPROVAL"

    # Pending Exp 3B cannot authorize training
    with pytest.raises(TrainingAuthorizationError, match="not approved"):
        tr.assert_training_authorized(auth_artifact_path=pend_p, entry_point=SCOPED_V2_ENTRY_POINT)

    # Mandatory initialize_from before authorization consumption
    with pytest.raises(ContractViolationError, match="initialize-from"):
        tr.train(auth_artifact_path=pend_p, entry_point=SCOPED_V2_ENTRY_POINT, initialize_from=None)

    # Approved Exp 3B passes Exp 3B verifier
    approved = dict(art)
    approved["approval_status"] = APPROVED_STATUS
    approved["approver_identity"] = "SUNIL KUMAR CHAVHAN"
    approved["integrity_sha256"] = compute_v2_integrity_sha256(approved)
    app_p = tmp_path / "exp3b.approved.json"
    app_p.write_text(json.dumps(approved, indent=2), encoding="utf-8")

    verified = tr.assert_training_authorized(auth_artifact_path=app_p, entry_point=SCOPED_V2_ENTRY_POINT)
    assert verified["authorization_id"] == SCOPED_EXP3B_AUTHORIZATION_ID

    # Exp 3B artifact CANNOT authorize Exp 3A or Exp 2
    with pytest.raises(TrainingAuthorizationError, match="authorization_id"):
        verify_scoped_training_authorization_exp3a(
            app_p,
            experiment_id="hctt256_stage3_exp3a_unit_invariant_state_scaling_v2",
            model_identifier="HOROS-WM-vNext-alpha",
            resolved_runtime_config_sha256=tr.config_sha256,
            parent_checkpoint_sha256=cfg.parent_checkpoint_sha256,
            train_split_sha256=cfg.expected_train_split_sha256,
            val_split_sha256=cfg.expected_val_split_sha256,
            epochs=40,
            batch_size=32,
            seed=3402026,
            objective_sha256=tr.objective_sha256,
            output_dir="Research-002/experiments/hctt256_third_training/runs/exp3a_v2",
            checkpoint_dir="Research-002/experiments/hctt256_third_training/checkpoints/exp3a_v2",
            entry_point=SCOPED_V2_ENTRY_POINT,
            candidate_config_sha256=cfg.candidate_config_sha256,
            now_utc=now,
        )

    with pytest.raises(TrainingAuthorizationError, match="authorization_id"):
        verify_scoped_training_authorization_v2(
            app_p,
            experiment_id="hctt256_stage3_exp2_objective_v2_1",
            model_identifier="HOROS-WM-vNext-alpha",
            resolved_runtime_config_sha256=tr.config_sha256,
            parent_checkpoint_sha256=cfg.parent_checkpoint_sha256,
            train_split_sha256=cfg.expected_train_split_sha256,
            val_split_sha256=cfg.expected_val_split_sha256,
            epochs=40,
            batch_size=32,
            seed=3402026,
            objective_sha256=tr.objective_sha256,
            output_dir="Research-002/experiments/hctt256_second_training/runs/v2_1",
            checkpoint_dir="Research-002/experiments/hctt256_second_training/checkpoints/v2_1",
            entry_point=SCOPED_V2_ENTRY_POINT,
            candidate_config_sha256=cfg.candidate_config_sha256,
            now_utc=now,
        )

    # Exp 3A artifact CANNOT authorize Exp 3B
    exp3a_art = dict(approved)
    exp3a_art["authorization_id"] = SCOPED_EXP3A_AUTHORIZATION_ID
    exp3a_art["spec_sha256"] = compute_v2_spec_sha256(exp3a_art)
    exp3a_art["integrity_sha256"] = compute_v2_integrity_sha256(exp3a_art)
    exp3a_p = tmp_path / "exp3a.approved.json"
    exp3a_p.write_text(json.dumps(exp3a_art, indent=2), encoding="utf-8")
    with pytest.raises(TrainingAuthorizationError, match="authorization_id"):
        tr.assert_training_authorized(auth_artifact_path=exp3a_p, entry_point=SCOPED_V2_ENTRY_POINT)
