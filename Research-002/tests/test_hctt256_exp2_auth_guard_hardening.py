"""Synthetic authorization guard & TOCTOU hardening tests for HCTT-256 Exp2 (zero production data)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading
from unittest.mock import patch

import pytest

import world_model_vnext.scoped_training_auth_v2 as auth_v2_mod
from world_model_vnext.scoped_training_auth_v2 import (
    APPROVED_STATUS,
    PENDING_STATUS,
    compute_v2_integrity_sha256,
    compute_v2_spec_sha256,
    mark_authorization_v2_consumed,
    verify_scoped_training_authorization_v2,
)
from world_model_vnext.runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED, TrainingAuthorizationError
import world_model_vnext.trainer as trainer_mod
from world_model_vnext.trainer import HCTTExperimentTrainer, HCTTTrainingConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP2_DIR = REPO_ROOT / "Research-002" / "experiments" / "hctt256_second_training"
CAND_CFG_PATH = EXP2_DIR / "hctt256_experiment2_config_candidate.json"
V2_AUTH_PATH = EXP2_DIR / "hctt256_experiment2_scoped_training_authorization.json"


def _make_approved_v2_artifact(
    tmp_path: Path,
    *,
    overrides: dict | None = None,
    name: str = "auth_v2.json",
) -> tuple[Path, dict]:
    base = json.loads(V2_AUTH_PATH.read_text(encoding="utf-8"))
    now = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    base["created_at_utc"] = (now - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    base["expires_at_utc"] = (now + timedelta(days=7)).isoformat().replace("+00:00", "Z")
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


@pytest.mark.parametrize(
    "train_perm,exec_auth",
    [
        (0, 1),
        (1, 0),
        (1, 1),
    ],
)
def test_v2_never_bypasses_and_rejects_nonzero_global_flags(tmp_path: Path, train_perm: int, exec_auth: int):
    cfg = HCTTTrainingConfig.from_json(CAND_CFG_PATH)
    trainer = HCTTExperimentTrainer(train_config=cfg, repo_root=REPO_ROOT)
    auth_path, _ = _make_approved_v2_artifact(tmp_path)

    with (
        patch.object(trainer_mod, "TRAINING_PERMITTED", train_perm),
        patch.object(trainer_mod, "EXECUTION_AUTHORIZED", exec_auth),
        patch.object(auth_v2_mod, "TRAINING_PERMITTED", train_perm),
        patch.object(auth_v2_mod, "EXECUTION_AUTHORIZED", exec_auth),
    ):
        with pytest.raises(TrainingAuthorizationError, match="cannot bypass scoped authorization|requires TRAINING_PERMITTED == 0"):
            trainer.assert_training_authorized(
                auth_artifact_path=auth_path,
                entry_point="Research-002/scripts/train_hctt256.py",
            )


def test_v2_allows_only_zero_global_flags_and_preserves_v1(tmp_path: Path):
    cfg = HCTTTrainingConfig.from_json(CAND_CFG_PATH)
    trainer_v2 = HCTTExperimentTrainer(train_config=cfg, repo_root=REPO_ROOT)
    auth_path, _ = _make_approved_v2_artifact(tmp_path)

    # Global (0, 0) + valid approved artifact succeeds for v2
    meta = trainer_v2.assert_training_authorized(
        auth_artifact_path=auth_path,
        entry_point="Research-002/scripts/train_hctt256.py",
    )
    assert meta is not None and meta["approval_status"] == APPROVED_STATUS

    # V1 preserves global (1, 1) compatibility
    trainer_v1 = HCTTExperimentTrainer(train_config=HCTTTrainingConfig(device="cpu", objective_version="v1"), repo_root=REPO_ROOT)
    with (
        patch.object(trainer_mod, "TRAINING_PERMITTED", 1),
        patch.object(trainer_mod, "EXECUTION_AUTHORIZED", 1),
    ):
        assert trainer_v1.assert_training_authorized() is None


@pytest.mark.parametrize("bad_cand_sha", [None, "", "not-a-valid-sha", "Z" * 64, "a" * 64])
def test_mandatory_candidate_config_sha256_enforced(tmp_path: Path, bad_cand_sha):
    base_cfg = HCTTTrainingConfig.from_json(CAND_CFG_PATH)
    cfg_dict = base_cfg.to_dict()
    cfg_dict["device"] = "cpu"
    cfg_dict["candidate_config_sha256"] = bad_cand_sha
    trainer = HCTTExperimentTrainer(train_config=HCTTTrainingConfig(**cfg_dict), repo_root=REPO_ROOT)
    auth_path, _ = _make_approved_v2_artifact(tmp_path)

    with pytest.raises(TrainingAuthorizationError):
        trainer.assert_training_authorized(
            auth_artifact_path=auth_path,
            entry_point="Research-002/scripts/train_hctt256.py",
        )


def test_toctou_rejects_modified_artifact_status_change_and_expiry(tmp_path: Path):
    now = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    auth_path, verified = _make_approved_v2_artifact(tmp_path)

    # 1. Spec modified between verification and consumption
    tampered = dict(verified)
    tampered["seed"] = 999999
    tampered["spec_sha256"] = compute_v2_spec_sha256(tampered)
    tampered["integrity_sha256"] = compute_v2_integrity_sha256(tampered)
    auth_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(TrainingAuthorizationError, match="TOCTOU violation"):
        mark_authorization_v2_consumed(
            auth_path,
            expected_spec_sha256=verified["spec_sha256"],
            expected_integrity_sha256=verified["integrity_sha256"],
            now_utc=now,
        )

    # 2. Approval status reverted to PENDING between verification and consumption
    reverted = dict(verified)
    reverted["approval_status"] = PENDING_STATUS
    reverted["integrity_sha256"] = compute_v2_integrity_sha256(reverted)
    auth_path.write_text(json.dumps(reverted, indent=2), encoding="utf-8")
    with pytest.raises(TrainingAuthorizationError, match="not approved"):
        mark_authorization_v2_consumed(
            auth_path,
            expected_spec_sha256=verified["spec_sha256"],
            expected_integrity_sha256=verified["integrity_sha256"],
            now_utc=now,
        )

    # 3. Expired during the consumption window
    auth_path.write_text(json.dumps(verified, indent=2), encoding="utf-8")
    expired_now = datetime(2026, 12, 20, 0, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(TrainingAuthorizationError, match="expired"):
        mark_authorization_v2_consumed(
            auth_path,
            expected_spec_sha256=verified["spec_sha256"],
            expected_integrity_sha256=verified["integrity_sha256"],
            now_utc=expired_now,
        )


def test_simultaneous_consumers_and_lock_cleanup(tmp_path: Path):
    now = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    auth_path, verified = _make_approved_v2_artifact(tmp_path)

    barrier = threading.Barrier(2)
    results: list[str] = []
    lock = threading.Lock()

    def _worker():
        barrier.wait()
        try:
            mark_authorization_v2_consumed(
                auth_path,
                expected_spec_sha256=verified["spec_sha256"],
                expected_integrity_sha256=verified["integrity_sha256"],
                now_utc=now,
            )
            outcome = "CONSUMED"
        except TrainingAuthorizationError:
            outcome = "REJECTED"
        with lock:
            results.append(outcome)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert sorted(results) == ["CONSUMED", "REJECTED"]
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob("*.consume.lock"))

    # Repeated consumption is rejected
    with pytest.raises(TrainingAuthorizationError, match="already been consumed"):
        mark_authorization_v2_consumed(auth_path, now_utc=now)


def test_repo_pending_auth_and_global_flags_unchanged():
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0
    repo_auth = json.loads(V2_AUTH_PATH.read_text(encoding="utf-8"))
    assert repo_auth["approval_status"] == PENDING_STATUS
    assert repo_auth["consumed"] is False
    assert repo_auth["approver_identity"] is None
