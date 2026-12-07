"""Pure unit and read-only preflight tests for HCTT-256 first training preparation."""

from __future__ import annotations

from pathlib import Path
import pytest

from world_model_vnext.runner import TrainingAuthorizationError
from world_model_vnext.trainer import (
    EXPECTED_STAGE3_SPLIT_SHA256,
    HCTTExperimentTrainer,
    HCTTTrainingConfig,
    compute_split_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_training_blocked_by_governance_barrier() -> None:
    trainer = HCTTExperimentTrainer(repo_root=REPO_ROOT)
    with pytest.raises(TrainingAuthorizationError):
        trainer.train()


def test_pinned_config_and_preflight_on_stage3_dataset() -> None:
    cfg_path = REPO_ROOT / "Research-002" / "experiments" / "hctt256_first_training" / "hctt256_training_config.json"
    cfg = HCTTTrainingConfig.from_json(cfg_path)
    assert cfg.seed == 3402026
    assert cfg.expected_train_split_sha256 == EXPECTED_STAGE3_SPLIT_SHA256["train"]
    assert cfg.expected_val_split_sha256 == EXPECTED_STAGE3_SPLIT_SHA256["val"]
    assert cfg.expected_calib_split_sha256 == EXPECTED_STAGE3_SPLIT_SHA256["calib"]

    trainer = HCTTExperimentTrainer(train_config=cfg, repo_root=REPO_ROOT)
    summary = trainer.preflight_verify()
    assert summary["preflight_ok"] is True
    assert summary["training_permitted"] == 0
    assert summary["execution_authorized"] == 0
    assert summary["parameter_summary"]["total_parameters"] == 5_440_353
    assert summary["train_episodes"] == 700
    assert summary["val_episodes"] == 100
    assert summary["train_windows"] == 17_500
    assert summary["val_windows"] == 2_500


def test_checkpoint_save_and_resume_roundtrip_without_training(tmp_path: Path) -> None:
    trainer = HCTTExperimentTrainer(repo_root=REPO_ROOT)
    trainer.best_val_loss = 12.34
    ckpt_path = tmp_path / "test_ckpt.pt"
    trainer.save_checkpoint(
        ckpt_path,
        epoch=0,
        fingerprints=EXPECTED_STAGE3_SPLIT_SHA256,
        val_loss=12.34,
    )
    resumed = HCTTExperimentTrainer(repo_root=REPO_ROOT)
    payload = resumed.load_checkpoint(ckpt_path)
    assert payload["epoch"] == 0
    assert resumed.start_epoch == 0
    assert resumed.best_val_loss == pytest.approx(12.34)
    assert compute_split_sha256(["a", "b"]) == compute_split_sha256(["b", "a"])
