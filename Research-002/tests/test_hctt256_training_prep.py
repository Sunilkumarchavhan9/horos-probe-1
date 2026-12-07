"""Pure unit, isolation, and read-only preflight tests for HCTT-256 training hardening."""

from __future__ import annotations

import json
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import pytest
import torch

from world_model_vnext.contracts import ContractViolationError
from world_model_vnext.dataset import HCTTTemporalDataset
from world_model_vnext.runner import TrainingAuthorizationError
from world_model_vnext.target_loader import AuditTargetLoader
from world_model_vnext.trainer import (
    EXPECTED_STAGE3_SPLIT_SHA256,
    HCTTExperimentTrainer,
    HCTTTrainingConfig,
    compute_split_sha256,
    evaluate_b1_b4_validation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE3_ROOT = REPO_ROOT / "Research-002" / "experiments" / "stage3_production"


def test_training_blocked_by_governance_barrier() -> None:
    trainer = HCTTExperimentTrainer(repo_root=REPO_ROOT)
    with pytest.raises(TrainingAuthorizationError):
        trainer.train()


def test_strict_holdout_file_access_isolation() -> None:
    sm = json.loads((STAGE3_ROOT / "stage34_episode_split_manifest.json").read_text(encoding="utf-8"))
    train_ids = set(sm["splits"]["train"]["sample_ids"])
    val_ids = set(sm["splits"]["val"]["sample_ids"])
    calib_ids = set(sm["splits"]["calib"]["sample_ids"])
    test_ids = set(sm["splits"]["test"]["sample_ids"])
    sealed_ids = calib_ids | test_ids

    # Resolve canonical_episode_ids for sealed splits from accepted_manifest without opening privileged files
    accepted = json.loads((STAGE3_ROOT / "accepted_manifest.json").read_text(encoding="utf-8"))
    sealed_cids = {e["canonical_episode_id"] for e in accepted if e["sample_id"] in sealed_ids}

    opened_paths: list[str] = []
    orig_np_load = np.load
    orig_read_text = Path.read_text

    def tracked_np_load(file, *args, **kwargs):
        opened_paths.append(str(file))
        return orig_np_load(file, *args, **kwargs)

    def tracked_read_text(self, *args, **kwargs):
        opened_paths.append(str(self))
        return orig_read_text(self, *args, **kwargs)

    with patch("numpy.load", side_effect=tracked_np_load), patch.object(
        Path, "read_text", autospec=True, side_effect=tracked_read_text
    ):
        trainer = HCTTExperimentTrainer(repo_root=REPO_ROOT)
        train_ds, val_ds, audit_loader, _ = trainer.load_verified_datasets()

    assert len(train_ds.episodes) == 700
    assert len(val_ds.episodes) == 100
    assert set(audit_loader.targets_by_sample_id.keys()) == (train_ids | val_ids)

    for p_str in opened_paths:
        for sid in sealed_ids:
            assert sid not in p_str, f"Sealed calib/test NPZ opened: {p_str}"
        for cid in sealed_cids:
            assert f"{cid}.privileged.json" not in p_str, f"Sealed calib/test privileged file opened: {p_str}"


def test_allowlist_fails_closed_on_missing_sample_file(tmp_path: Path) -> None:
    (tmp_path / "training").mkdir()
    with pytest.raises(ContractViolationError):
        HCTTTemporalDataset(tmp_path / "training", allowed_sample_ids=["nonexistent_sample_id"])


def test_pinned_config_and_preflight_batches_per_epoch() -> None:
    cfg_path = REPO_ROOT / "Research-002" / "experiments" / "hctt256_first_training" / "hctt256_training_config.json"
    cfg = HCTTTrainingConfig.from_json(cfg_path)
    trainer = HCTTExperimentTrainer(train_config=cfg, repo_root=REPO_ROOT)
    summary = trainer.preflight_verify()

    assert summary["preflight_ok"] is True
    assert summary["training_permitted"] == 0
    assert summary["execution_authorized"] == 0
    assert summary["parameter_summary"]["total_parameters"] == 5_440_353
    assert summary["train_windows"] == 17_500
    assert summary["val_windows"] == 2_500
    # ceil(7000/32) + ceil(10500/32) = 219 + 329 = 548
    assert summary["train_batches_per_epoch"] == 548
    # ceil(1000/32) + ceil(1500/32) = 32 + 47 = 79
    assert summary["val_batches_per_epoch"] == 79


def test_checkpoint_fingerprint_mismatch_and_rng_resume(tmp_path: Path) -> None:
    trainer = HCTTExperimentTrainer(repo_root=REPO_ROOT)
    trainer.best_val_loss = 12.34
    trainer.best_epoch = 1
    # Advance RNG state before saving
    _ = random.random()
    _ = np.random.rand()
    _ = torch.rand(1)

    fingerprints = {
        "train_split_sha256": EXPECTED_STAGE3_SPLIT_SHA256["train"],
        "val_split_sha256": EXPECTED_STAGE3_SPLIT_SHA256["val"],
        "calib_split_sha256": EXPECTED_STAGE3_SPLIT_SHA256["calib"],
    }
    ckpt_path = tmp_path / "ckpt.pt"
    trainer.save_checkpoint(
        ckpt_path,
        epoch=2,
        fingerprints=fingerprints,
        val_loss=12.34,
    )
    expected_py = random.random()
    expected_np = float(np.random.rand())
    expected_th = float(torch.rand(1).item())

    # Corrupt RNG state then resume
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    resumed = HCTTExperimentTrainer(repo_root=REPO_ROOT)
    payload = resumed.load_checkpoint(ckpt_path, expected_fingerprints=fingerprints)
    assert payload["epoch"] == 2
    assert resumed.start_epoch == 2
    assert resumed.best_val_loss == pytest.approx(12.34)
    assert random.random() == pytest.approx(expected_py)
    assert float(np.random.rand()) == pytest.approx(expected_np)
    assert float(torch.rand(1).item()) == pytest.approx(expected_th)

    # Config mismatch must fail closed
    diff_cfg = HCTTTrainingConfig(learning_rate=1e-4)
    trainer_diff = HCTTExperimentTrainer(train_config=diff_cfg, repo_root=REPO_ROOT)
    with pytest.raises(ContractViolationError, match="config_sha256"):
        trainer_diff.load_checkpoint(ckpt_path)

    # Split fingerprint mismatch must fail closed
    with pytest.raises(ContractViolationError, match="train_split_sha256"):
        resumed.load_checkpoint(
            ckpt_path,
            expected_fingerprints={**fingerprints, "train_split_sha256": "deadbeef"},
        )


def test_best_checkpoint_restored_before_final_val_eval(tmp_path: Path) -> None:
    trainer = HCTTExperimentTrainer(repo_root=REPO_ROOT)
    _, val_ds, audit_loader, fingerprints = trainer.load_verified_datasets()

    # Save best.pt at epoch 1 with original weights
    trainer.best_val_loss = 5.0
    trainer.best_epoch = 1
    best_path = tmp_path / "best.pt"
    trainer.save_checkpoint(best_path, epoch=1, fingerprints=fingerprints, val_loss=5.0)
    best_weight_norm = sum(float(p.detach().abs().sum().item()) for p in trainer.model.parameters())

    # Mutate in-memory model & save last.pt at epoch 3 (worse val loss)
    with torch.no_grad():
        for p in trainer.model.parameters():
            p.add_(1.0)
            break
    last_path = tmp_path / "last.pt"
    trainer.save_checkpoint(last_path, epoch=3, fingerprints=fingerprints, val_loss=99.0)
    last_weight_norm = sum(float(p.detach().abs().sum().item()) for p in trainer.model.parameters())
    assert abs(last_weight_norm - best_weight_norm) > 1.0

    result = trainer._evaluate_best_checkpoint_on_val(
        best_ckpt_path=best_path,
        val_ds=val_ds,
        audit_loader=audit_loader,
        fingerprints=fingerprints,
    )
    restored_norm = sum(float(p.detach().abs().sum().item()) for p in trainer.model.parameters())
    assert result["selected_checkpoint_epoch"] == 1
    assert result["best_val_loss"] == pytest.approx(5.0)
    assert restored_norm == pytest.approx(best_weight_norm)
    assert last_path.is_file()


def test_validation_only_b1_b4_comparison() -> None:
    sm = json.loads((STAGE3_ROOT / "stage34_episode_split_manifest.json").read_text(encoding="utf-8"))
    val_ids = sm["splits"]["val"]["sample_ids"]
    val_ds = HCTTTemporalDataset(STAGE3_ROOT / "training", allowed_sample_ids=val_ids)
    audit_loader = AuditTargetLoader(STAGE3_ROOT, allowed_sample_ids=val_ids)

    res = evaluate_b1_b4_validation(
        val_ds=val_ds,
        audit_loader=audit_loader,
        checkpoint_root=REPO_ROOT / "Research-002" / "checkpoints" / "phase3_4",
        condition="M0_passive",
    )
    for task in ("compliant_prelift", "peg_in_hole"):
        for arch in ("B1", "B2", "B3"):
            assert res[task][arch]["horizon_metrics"]["H_1"]["n_valid_windows"] > 0
            assert "unsupported_metrics" in res[task][arch]
        assert res[task]["B4"]["status"] == "CONFORMAL_CALIBRATION_ARTIFACT_ONLY"
    assert compute_split_sha256(["a", "b"]) == compute_split_sha256(["b", "a"])
