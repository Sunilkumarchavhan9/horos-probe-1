"""Security, governance, and isolation tests for scoped HCTT-256 offline training authorization."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from world_model_vnext.contracts import HCTTArchitectureConfig, LOCKED_HCTT_CONFIG
from world_model_vnext.runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED, HCTTTrainingRunner, TrainingAuthorizationError
from world_model_vnext.scoped_training_auth import (
    APPROVED_STATUS,
    PENDING_STATUS,
    SCOPED_BATCH_SIZE,
    SCOPED_CONFIG_SHA256,
    SCOPED_ENTRY_POINT,
    SCOPED_EXPERIMENT_ID,
    SCOPED_MAX_EPOCHS,
    SCOPED_MODEL_IDENTIFIER,
    SCOPED_SEED,
    SCOPED_TRAIN_SPLIT_SHA256,
    SCOPED_VAL_SPLIT_SHA256,
    compute_integrity_sha256,
    mark_authorization_consumed,
    verify_scoped_training_authorization,
)
from world_model_vnext.trainer import HCTTExperimentTrainer, HCTTTrainingConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMITTED_AUTH_PATH = (
    REPO_ROOT
    / "Research-002"
    / "experiments"
    / "hctt256_first_training"
    / "hctt256_scoped_training_authorization.json"
)
P64_MANIFEST_PATH = (
    REPO_ROOT
    / "Research-002"
    / "experiments"
    / "p64_0_1_active_probe_registration"
    / "p64_0_1_registration_manifest.json"
)


def _make_approved_copy(tmp_path: Path, **overrides) -> Path:
    data = json.loads(COMMITTED_AUTH_PATH.read_text(encoding="utf-8"))
    data["approval_status"] = APPROVED_STATUS
    data["approver_identity"] = "human_reviewer_test"
    data["consumed"] = False
    data["consumed_at_utc"] = None
    data.update(overrides)
    data["integrity_sha256"] = compute_integrity_sha256(data)
    out = tmp_path / "approved_auth.json"
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out


def _verify(auth_path: Path, **kwargs):
    params = dict(
        experiment_id=SCOPED_EXPERIMENT_ID,
        model_identifier=SCOPED_MODEL_IDENTIFIER,
        config_sha256=SCOPED_CONFIG_SHA256,
        train_split_sha256=SCOPED_TRAIN_SPLIT_SHA256,
        val_split_sha256=SCOPED_VAL_SPLIT_SHA256,
        epochs=SCOPED_MAX_EPOCHS,
        batch_size=SCOPED_BATCH_SIZE,
        seed=SCOPED_SEED,
        entry_point=SCOPED_ENTRY_POINT,
        now_utc=datetime(2026, 12, 8, 0, 0, tzinfo=timezone.utc),
    )
    params.update(kwargs)
    return verify_scoped_training_authorization(auth_path, **params)


def test_committed_and_pending_artifacts_block_training(tmp_path: Path) -> None:
    pending_data = json.loads(COMMITTED_AUTH_PATH.read_text(encoding="utf-8"))
    pending_data["approval_status"] = PENDING_STATUS
    pending_data["approver_identity"] = None
    pending_data["consumed"] = False
    pending_data["consumed_at_utc"] = None
    pending_data["integrity_sha256"] = compute_integrity_sha256(pending_data)
    pending_path = tmp_path / "pending_auth.json"
    pending_path.write_text(json.dumps(pending_data, indent=2), encoding="utf-8")

    trainer = HCTTExperimentTrainer(repo_root=REPO_ROOT)
    with pytest.raises(TrainingAuthorizationError):
        trainer.train(auth_artifact_path=None)
    with pytest.raises(TrainingAuthorizationError, match="PENDING_HUMAN_APPROVAL"):
        trainer.train(auth_artifact_path=pending_path)
    # Committed artifact must also block re-execution (either pending or already consumed)
    with pytest.raises(TrainingAuthorizationError):
        trainer.train(auth_artifact_path=COMMITTED_AUTH_PATH)


def test_wrong_experiment_id_rejected(tmp_path: Path) -> None:
    auth_path = _make_approved_copy(tmp_path)
    with pytest.raises(TrainingAuthorizationError, match="Experiment ID mismatch"):
        _verify(auth_path, experiment_id="other_experiment_v2")


def test_wrong_config_fingerprint_rejected(tmp_path: Path) -> None:
    auth_path = _make_approved_copy(tmp_path)
    with pytest.raises(TrainingAuthorizationError, match="Config SHA-256 mismatch"):
        _verify(auth_path, config_sha256="0" * 64)


def test_wrong_dataset_fingerprints_rejected(tmp_path: Path) -> None:
    auth_path = _make_approved_copy(tmp_path)
    with pytest.raises(TrainingAuthorizationError, match="Train split SHA-256"):
        _verify(auth_path, train_split_sha256="1" * 64)
    with pytest.raises(TrainingAuthorizationError, match="Val split SHA-256"):
        _verify(auth_path, val_split_sha256="2" * 64)


def test_modified_authorization_artifact_rejected(tmp_path: Path) -> None:
    auth_path = _make_approved_copy(tmp_path)
    tampered = json.loads(auth_path.read_text(encoding="utf-8"))
    tampered["max_epochs"] = 100
    auth_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(TrainingAuthorizationError, match="spec_sha256"):
        _verify(auth_path)


def test_expired_and_consumed_authorization_rejected(tmp_path: Path) -> None:
    auth_path = _make_approved_copy(tmp_path)
    # Valid before expiration
    _verify(auth_path)

    # Expired
    with pytest.raises(TrainingAuthorizationError, match="expired"):
        _verify(auth_path, now_utc=datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc))

    # Consumed
    mark_authorization_consumed(auth_path, now_utc=datetime(2026, 12, 8, 1, 0, tzinfo=timezone.utc))
    with pytest.raises(TrainingAuthorizationError, match="already been consumed"):
        _verify(auth_path)


def test_other_models_simulator_and_active_probing_remain_blocked(tmp_path: Path) -> None:
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0

    # Other model identifier rejected by scoped auth
    auth_path = _make_approved_copy(tmp_path)
    with pytest.raises(TrainingAuthorizationError, match="Model identifier mismatch"):
        _verify(auth_path, model_identifier="OTHER-MODEL-v1")

    # Wrong entry point rejected
    with pytest.raises(TrainingAuthorizationError, match="Entry point"):
        _verify(auth_path, entry_point="Research-002/scripts/run_phase34_training.py")

    # Stage 3.4 runner remains locked
    runner = HCTTTrainingRunner(LOCKED_HCTT_CONFIG)
    with pytest.raises(TrainingAuthorizationError):
        runner.train()

    # Active probing & simulator execution remain blocked in P64.0.1 manifest
    p64_manifest = json.loads(P64_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert p64_manifest["governance"]["EXECUTION_AUTHORIZED"] == 0
    assert p64_manifest["governance"]["TRAINING_PERMITTED"] == 0
    assert p64_manifest["decisions"]["P64-EXEC"] == "PENDING_HUMAN_SIGN_OFF"
