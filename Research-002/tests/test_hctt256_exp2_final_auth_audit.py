"""Synthetic final authorization & lifecycle tests for HCTT-256 Experiment 2 (zero production data)."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from world_model_vnext.contracts import ContractViolationError, HCTTArchitectureConfig, LOCKED_HCTT_CONFIG
from world_model_vnext.hctt import HCTTWorldModel
from world_model_vnext.losses_v2 import HCTTObjectiveV2Config
from world_model_vnext.runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED, TrainingAuthorizationError
from world_model_vnext.scoped_training_auth_v2 import (
    APPROVED_STATUS,
    PENDING_STATUS,
    SCOPED_V2_AUTHORIZATION_ID,
    SCOPED_V2_NORM_SCHEMA_VERSION,
    SCOPED_V2_OBJECTIVE_VERSION,
    SCOPED_V2_SAMPLER_VERSION,
    compute_v2_integrity_sha256,
    compute_v2_spec_sha256,
    mark_authorization_v2_consumed,
    verify_scoped_training_authorization_v2,
)
from world_model_vnext.trainer import (
    HCTTExperimentTrainer,
    HCTTTrainingConfig,
    compute_config_sha256,
    compute_split_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP1_AUTH_PATH = REPO_ROOT / "Research-002" / "experiments" / "hctt256_first_training" / "hctt256_scoped_training_authorization.json"
EXP2_DIR = REPO_ROOT / "Research-002" / "experiments" / "hctt256_second_training"
CAND_CFG_PATH = EXP2_DIR / "hctt256_experiment2_config_candidate.json"
V2_AUTH_PATH = EXP2_DIR / "hctt256_experiment2_scoped_training_authorization.json"


def _make_approved_v2_artifact(
    tmp_path: Path,
    *,
    now: datetime | None = None,
    overrides: dict | None = None,
    name: str = "auth_v2.json",
) -> tuple[Path, dict]:
    base = json.loads(V2_AUTH_PATH.read_text(encoding="utf-8"))
    ref_now = now or datetime.now(timezone.utc)
    base["created_at_utc"] = (ref_now - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    base["expires_at_utc"] = (ref_now + timedelta(days=7)).isoformat().replace("+00:00", "Z")
    base["approval_status"] = APPROVED_STATUS
    base["approver_identity"] = "synthetic_reviewer"
    base["consumed"] = False
    base["consumed_at_utc"] = None
    if overrides:
        base.update(overrides)
    base["spec_sha256"] = compute_v2_spec_sha256(base)
    base["integrity_sha256"] = compute_v2_integrity_sha256(base)
    out = tmp_path / name
    out.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
    return out, base


def _verify_with_defaults(auth_path: Path | None, *, overrides: dict | None = None) -> dict:
    cfg = HCTTTrainingConfig.from_json(CAND_CFG_PATH)
    runtime_sha = compute_config_sha256(cfg, LOCKED_HCTT_CONFIG)
    obj_sha = HCTTObjectiveV2Config(**cfg.objective_v2_config).config_sha256
    kwargs = {
        "experiment_id": cfg.experiment_id,
        "model_identifier": LOCKED_HCTT_CONFIG.model_identifier,
        "resolved_runtime_config_sha256": runtime_sha,
        "parent_checkpoint_sha256": cfg.parent_checkpoint_sha256,
        "train_split_sha256": cfg.expected_train_split_sha256,
        "val_split_sha256": cfg.expected_val_split_sha256,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "seed": cfg.seed,
        "objective_sha256": obj_sha,
        "output_dir": cfg.output_dir,
        "checkpoint_dir": cfg.checkpoint_dir,
        "entry_point": "Research-002/scripts/train_hctt256.py",
        "candidate_config_sha256": cfg.candidate_config_sha256,
        "objective_version": SCOPED_V2_OBJECTIVE_VERSION,
        "task_sampler_version": SCOPED_V2_SAMPLER_VERSION,
        "normalization_schema_version": SCOPED_V2_NORM_SCHEMA_VERSION,
        "now_utc": datetime.now(timezone.utc),
    }
    if overrides:
        kwargs.update(overrides)
    return verify_scoped_training_authorization_v2(auth_path, **kwargs)


def test_global_governance_and_repo_artifacts_remain_locked():
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0

    v2_auth = json.loads(V2_AUTH_PATH.read_text(encoding="utf-8"))
    assert v2_auth["approval_status"] == PENDING_STATUS
    assert v2_auth["approver_identity"] is None
    assert v2_auth["consumed"] is False
    assert v2_auth["consumed_at_utc"] is None
    assert v2_auth["authorization_id"] == SCOPED_V2_AUTHORIZATION_ID

    v1_auth = json.loads(EXP1_AUTH_PATH.read_text(encoding="utf-8"))
    assert v1_auth["experiment_id"] == "hctt256_stage3_first_training_v1"
    assert v1_auth["consumed"] is True


def test_rejects_missing_pending_expired_early_and_consumed(tmp_path: Path):
    now = datetime.now(timezone.utc)
    with pytest.raises(TrainingAuthorizationError, match="no v2 authorization artifact"):
        _verify_with_defaults(None, overrides={"now_utc": now})

    with pytest.raises(TrainingAuthorizationError, match="not approved"):
        _verify_with_defaults(V2_AUTH_PATH, overrides={"now_utc": now})

    expired_path, _ = _verify_and_make_expired(tmp_path, now=now)
    with pytest.raises(TrainingAuthorizationError, match="expired"):
        _verify_with_defaults(expired_path, overrides={"now_utc": now})

    future_created, _ = _make_approved_v2_artifact(
        tmp_path,
        now=now,
        overrides={
            "created_at_utc": (now + timedelta(days=1)).isoformat().replace("+00:00", "Z"),
            "expires_at_utc": (now + timedelta(days=7)).isoformat().replace("+00:00", "Z"),
        },
        name="future_auth.json",
    )
    with pytest.raises(TrainingAuthorizationError, match="before created_at_utc"):
        _verify_with_defaults(future_created, overrides={"now_utc": now})

    consumed_path, _ = _make_approved_v2_artifact(
        tmp_path,
        now=now,
        overrides={
            "consumed": True,
            "consumed_at_utc": (now - timedelta(minutes=30)).isoformat().replace("+00:00", "Z"),
        },
        name="consumed_auth.json",
    )
    with pytest.raises(TrainingAuthorizationError, match="already been consumed"):
        _verify_with_defaults(consumed_path, overrides={"now_utc": now})


def _verify_and_make_expired(tmp_path: Path, *, now: datetime | None = None):
    ref_now = now or datetime.now(timezone.utc)
    return _make_approved_v2_artifact(
        tmp_path,
        now=ref_now,
        overrides={
            "created_at_utc": (ref_now - timedelta(days=7)).isoformat().replace("+00:00", "Z"),
            "expires_at_utc": (ref_now - timedelta(days=1)).isoformat().replace("+00:00", "Z"),
        },
        name="expired_auth.json",
    )


@pytest.mark.parametrize(
    "override_key,override_val,match_text",
    [
        ("candidate_config_sha256", "a" * 64, "candidate_config_sha256"),
        ("resolved_runtime_config_sha256", "b" * 64, "resolved_runtime_config_sha256"),
        ("parent_checkpoint_sha256", "c" * 64, "parent_checkpoint_sha256"),
        ("train_split_sha256", "d" * 64, "train_split_sha256"),
        ("val_split_sha256", "e" * 64, "val_split_sha256"),
        ("objective_sha256", "f" * 64, "objective_v2_sha256"),
        ("objective_version", "hctt256_objective_v99", "objective_version"),
        ("task_sampler_version", "wrong_sampler_v0", "task_sampler_version"),
        ("normalization_schema_version", "wrong_norm_v0", "normalization_schema_version"),
        ("output_dir", "Research-002/experiments/hctt256_first_training/runs/v1", "output_dir"),
        ("checkpoint_dir", "Research-002/experiments/hctt256_first_training/checkpoints/v1", "checkpoint_dir"),
        ("epochs", 41, "max_epochs"),
        ("batch_size", 16, "batch_size"),
        ("seed", 12345, "seed"),
        ("entry_point", "Research-002/scripts/rogue_train.py", "permitted_entry_point"),
        ("experiment_id", "other_experiment", "experiment_id"),
    ],
)
def test_rejects_every_runtime_binding_mismatch(tmp_path: Path, override_key: str, override_val, match_text: str):
    auth_path, _ = _make_approved_v2_artifact(tmp_path)
    with pytest.raises(TrainingAuthorizationError, match=match_text):
        _verify_with_defaults(auth_path, overrides={override_key: override_val})


def test_atomic_single_use_consumption_and_lock_protection(tmp_path: Path):
    now = datetime.now(timezone.utc)
    auth_path, _ = _make_approved_v2_artifact(tmp_path, now=now)
    verified = _verify_with_defaults(auth_path, overrides={"now_utc": now})
    mark_authorization_v2_consumed(
        auth_path,
        expected_spec_sha256=verified["spec_sha256"],
        expected_integrity_sha256=verified["integrity_sha256"],
        now_utc=now,
    )
    data = json.loads(auth_path.read_text(encoding="utf-8"))
    assert data["consumed"] is True
    assert data["consumed_at_utc"] is not None

    with pytest.raises(TrainingAuthorizationError, match="already been consumed"):
        mark_authorization_v2_consumed(
            auth_path,
            expected_spec_sha256=verified["spec_sha256"],
            expected_integrity_sha256=verified["integrity_sha256"],
            now_utc=now,
        )

    with pytest.raises(TrainingAuthorizationError, match="already been consumed"):
        _verify_with_defaults(auth_path, overrides={"now_utc": now})

    # Simulate concurrent lock file present
    auth2_path, _ = _make_approved_v2_artifact(tmp_path, now=now, name="auth2.json")
    verified2 = _verify_with_defaults(auth2_path, overrides={"now_utc": now})
    lock_path = auth2_path.with_name(f"{auth2_path.name}.consume.lock")
    lock_path.write_text("", encoding="utf-8")
    try:
        with pytest.raises(TrainingAuthorizationError, match="Concurrent or duplicate consumption"):
            mark_authorization_v2_consumed(
                auth2_path,
                expected_spec_sha256=verified2["spec_sha256"],
                expected_integrity_sha256=verified2["integrity_sha256"],
                now_utc=now,
            )
    finally:
        lock_path.unlink(missing_ok=True)


def test_parent_init_failure_does_not_consume_authorization(tmp_path: Path):
    arch = HCTTArchitectureConfig(d_model=32, num_layers=1, num_heads=2, d_head=16, dropout=0.0)
    torch.manual_seed(7)
    model = HCTTWorldModel(arch)
    bad_ckpt = tmp_path / "bad_parent.pt"
    torch.save({"arch_config": asdict(arch), "model_state_dict": model.state_dict()}, bad_ckpt)

    base_cfg = HCTTTrainingConfig.from_json(CAND_CFG_PATH)
    cfg_dict = base_cfg.to_dict()
    train_sids = [f"tr_{i:03d}" for i in range(2)]
    val_sids = [f"va_{i:03d}" for i in range(2)]
    train_sha = compute_split_sha256(train_sids)
    val_sha = compute_split_sha256(val_sids)
    cfg_dict["device"] = "cpu"
    cfg_dict["candidate_config_sha256"] = base_cfg.candidate_config_sha256
    cfg_dict["expected_train_split_sha256"] = train_sha
    cfg_dict["expected_val_split_sha256"] = val_sha
    cfg_dict["output_dir"] = str(tmp_path / "runs")
    cfg_dict["checkpoint_dir"] = str(tmp_path / "ckpts")
    cfg = HCTTTrainingConfig(**cfg_dict)
    trainer = HCTTExperimentTrainer(train_config=cfg, arch_config=arch, repo_root=REPO_ROOT)

    auth_path, _ = _make_approved_v2_artifact(
        tmp_path,
        overrides={
            "resolved_runtime_config_sha256": trainer.config_sha256,
            "train_split_sha256": train_sha,
            "val_split_sha256": val_sha,
            "output_dir": cfg.output_dir.replace("\\", "/"),
            "checkpoint_dir": cfg.checkpoint_dir.replace("\\", "/"),
        },
        name="parent_fail_auth.json",
    )

    mock_ds = SimpleNamespace(episodes=[], windows=[])
    mock_audit = SimpleNamespace(targets_by_sample_id={})
    mock_fp = {"train_split_sha256": train_sha, "val_split_sha256": val_sha}

    with (
        patch.object(trainer, "load_verified_datasets", return_value=(mock_ds, mock_ds, mock_audit, mock_fp)),
        patch.object(trainer, "prepare_v2_statistics", return_value=(SimpleNamespace(), torch.ones(5))),
    ):
        with pytest.raises(ContractViolationError, match="Parent checkpoint SHA-256 mismatch"):
            trainer.train(
                initialize_from=bad_ckpt,
                auth_artifact_path=auth_path,
                entry_point="Research-002/scripts/train_hctt256.py",
            )

    # Critical: token must remain unconsumed after parent-init failure!
    post_auth = json.loads(auth_path.read_text(encoding="utf-8"))
    assert post_auth["consumed"] is False
    assert post_auth["consumed_at_utc"] is None
