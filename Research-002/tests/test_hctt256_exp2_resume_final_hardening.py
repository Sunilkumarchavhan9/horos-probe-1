"""Synthetic security & correctness hardening tests for HCTT-256 Exp2 resume (zero production data)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
from unittest.mock import patch

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "Research-002" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_hctt256  # noqa: E402

_IMPL_TEST_PATH = Path(__file__).resolve().with_name("test_hctt256_exp2_resume_implementation.py")
_impl_spec = importlib.util.spec_from_file_location("_resume_impl_fixtures", _IMPL_TEST_PATH)
assert _impl_spec is not None and _impl_spec.loader is not None
_impl_mod = importlib.util.module_from_spec(_impl_spec)
_impl_spec.loader.exec_module(_impl_mod)
_make_mock_datasets = _impl_mod._make_mock_datasets
_setup_synthetic_resume_fixture = _impl_mod._setup_synthetic_resume_fixture
_tiny_arch = _impl_mod._tiny_arch
from world_model_vnext.contracts import ContractViolationError  # noqa: E402
from world_model_vnext.runner import TrainingAuthorizationError  # noqa: E402
from world_model_vnext.scoped_training_auth_v2 import (  # noqa: E402
    APPROVED_STATUS,
    PENDING_STATUS,
    SCOPED_V2_AUTHORIZATION_ID,
    SCOPED_V2_NORM_SCHEMA_VERSION,
    SCOPED_V2_OBJECTIVE_VERSION,
    SCOPED_V2_SAMPLER_VERSION,
    compute_v2_integrity_sha256,
    compute_v2_spec_sha256,
    generate_pending_resume_authorization_v2,
    mark_authorization_v2_consumed,
    verify_scoped_resume_authorization_v2,
)
from world_model_vnext.trainer import HCTTExperimentTrainer, HCTTTrainingConfig  # noqa: E402

EXP2_DIR = REPO_ROOT / "Research-002" / "experiments" / "hctt256_second_training"
CAND_CFG_PATH = EXP2_DIR / "hctt256_experiment2_config_candidate.json"


def test_stage_a_blocks_deserialization_on_pending_invalid_expired_consumed_mismatched(tmp_path: Path):
    fx = _setup_synthetic_resume_fixture(tmp_path)

    # 1. Pending
    pending_p = tmp_path / "pending.json"
    pending_p.write_text(json.dumps(fx["pending_res_auth"], indent=2), encoding="utf-8")

    # 2. Invalid integrity (corrupt only integrity_sha256 so spec_sha256 remains valid)
    invalid_art = json.loads(fx["res_auth_path"].read_text(encoding="utf-8"))
    invalid_art["integrity_sha256"] = "0" * 64
    invalid_p = tmp_path / "invalid.json"
    invalid_p.write_text(json.dumps(invalid_art, indent=2), encoding="utf-8")

    # 3. Expired (recompute both spec and integrity digests so expiry guard is reached)
    from world_model_vnext.scoped_training_auth_v2 import compute_v2_resume_spec_sha256

    exp_art = json.loads(fx["res_auth_path"].read_text(encoding="utf-8"))
    exp_art["created_at_utc"] = (fx["now"] - timedelta(days=10)).isoformat().replace("+00:00", "Z")
    exp_art["expires_at_utc"] = (fx["now"] - timedelta(days=1)).isoformat().replace("+00:00", "Z")
    exp_art["spec_sha256"] = compute_v2_resume_spec_sha256(exp_art)
    exp_art["integrity_sha256"] = compute_v2_integrity_sha256(exp_art)
    exp_p = tmp_path / "expired.json"
    exp_p.write_text(json.dumps(exp_art, indent=2), encoding="utf-8")

    # 4. Consumed
    cons_art = json.loads(fx["res_auth_path"].read_text(encoding="utf-8"))
    cons_art["consumed"] = True
    cons_art["consumed_at_utc"] = fx["now"].isoformat().replace("+00:00", "Z")
    cons_art["integrity_sha256"] = compute_v2_integrity_sha256(cons_art)
    cons_p = tmp_path / "consumed.json"
    cons_p.write_text(json.dumps(cons_art, indent=2), encoding="utf-8")

    def _forbid_torch_load(*args, **kwargs):
        raise AssertionError("torch.load must NOT be called before Stage A authorization passes!")

    with patch("world_model_vnext.trainer.torch.load", side_effect=_forbid_torch_load):
        for bad_auth_p, expected_match in (
            (pending_p, None),
            (invalid_p, None),
            (exp_p, "expired"),
            (cons_p, None),
        ):
            with pytest.raises(TrainingAuthorizationError, match=expected_match):
                fx["res_trainer"].train(
                    resume_from=fx["last_path"],
                    auth_artifact_path=bad_auth_p,
                    entry_point="Research-002/scripts/train_hctt256.py",
                    source_best_checkpoint=fx["best_path"],
                    original_auth_artifact_path=fx["orig_auth_path"],
                )


def test_original_auth_tampering_detected_via_recomputed_digests(tmp_path: Path):
    fx = _setup_synthetic_resume_fixture(tmp_path)
    orig = json.loads(fx["orig_auth_path"].read_text(encoding="utf-8"))
    # Alter a field without recomputing stored integrity_sha256
    tampered_orig = dict(orig)
    tampered_orig["approver_identity"] = "attacker"
    tampered_p = tmp_path / "tampered_orig.json"
    tampered_p.write_text(json.dumps(tampered_orig, indent=2), encoding="utf-8")

    with pytest.raises(TrainingAuthorizationError, match="integrity_sha256 integrity check failed"):
        verify_scoped_resume_authorization_v2(
            fx["res_auth_path"],
            experiment_id=fx["res_cfg"].experiment_id,
            model_identifier=fx["arch"].model_identifier,
            original_authorization_id=SCOPED_V2_AUTHORIZATION_ID,
            original_authorization_integrity_sha256=fx["orig_auth"]["integrity_sha256"],
            resume_checkpoint_sha256=fx["last_sha"],
            source_best_checkpoint_sha256=fx["best_sha"],
            candidate_config_sha256=fx["res_cfg"].candidate_config_sha256 or "",
            resolved_runtime_config_sha256=fx["orig_trainer"].config_sha256,
            resume_compatibility_sha256=fx["res_trainer"].resume_compatibility_sha256,
            objective_version=SCOPED_V2_OBJECTIVE_VERSION,
            objective_sha256=fx["res_trainer"].objective_sha256,
            task_sampler_version=SCOPED_V2_SAMPLER_VERSION,
            normalization_schema_version=SCOPED_V2_NORM_SCHEMA_VERSION,
            train_split_sha256=fx["train_sha"],
            val_split_sha256=fx["val_sha"],
            max_epochs=fx["res_cfg"].epochs,
            batch_size=fx["res_cfg"].batch_size,
            seed=fx["res_cfg"].seed,
            output_dir=fx["res_cfg"].output_dir,
            checkpoint_dir=fx["res_cfg"].checkpoint_dir,
            entry_point="Research-002/scripts/train_hctt256.py",
            original_auth_artifact_path=tampered_p,
        )

    # Unchanged original consumed authorization passes
    verified = verify_scoped_resume_authorization_v2(
        fx["res_auth_path"],
        experiment_id=fx["res_cfg"].experiment_id,
        model_identifier=fx["arch"].model_identifier,
        original_authorization_id=SCOPED_V2_AUTHORIZATION_ID,
        original_authorization_integrity_sha256=fx["orig_auth"]["integrity_sha256"],
        resume_checkpoint_sha256=fx["last_sha"],
        source_best_checkpoint_sha256=fx["best_sha"],
        candidate_config_sha256=fx["res_cfg"].candidate_config_sha256 or "",
        resolved_runtime_config_sha256=fx["orig_trainer"].config_sha256,
        resume_compatibility_sha256=fx["res_trainer"].resume_compatibility_sha256,
        objective_version=SCOPED_V2_OBJECTIVE_VERSION,
        objective_sha256=fx["res_trainer"].objective_sha256,
        task_sampler_version=SCOPED_V2_SAMPLER_VERSION,
        normalization_schema_version=SCOPED_V2_NORM_SCHEMA_VERSION,
        train_split_sha256=fx["train_sha"],
        val_split_sha256=fx["val_sha"],
        max_epochs=fx["res_cfg"].epochs,
        batch_size=fx["res_cfg"].batch_size,
        seed=fx["res_cfg"].seed,
        output_dir=fx["res_cfg"].output_dir,
        checkpoint_dir=fx["res_cfg"].checkpoint_dir,
        entry_point="Research-002/scripts/train_hctt256.py",
        original_auth_artifact_path=fx["orig_auth_path"],
    )
    assert verified["approval_status"] == APPROVED_STATUS


def test_snapshot_prevents_toctou_checkpoint_substitution(tmp_path: Path):
    fx = _setup_synthetic_resume_fixture(tmp_path, max_epochs=11, patience=8)
    res_trainer = fx["res_trainer"]
    mock_bundle = _make_mock_datasets(fx["train_sids"], fx["val_sids"], fx["train_sha"], fx["val_sha"])

    orig_verify = train_hctt256.HCTTExperimentTrainer._capture_checkpoint_snapshot
    call_count = {"n": 0}

    def _capture_and_mutate_source(src_path: Path, snap_dir: Path, label: str):
        snap, sha = orig_verify(src_path, snap_dir, label)
        call_count["n"] += 1
        if label == "last":
            # Mutate the source last.pt on disk AFTER snapshot capture!
            src_path.write_bytes(b"substituted_corrupt_bytes")
        return snap, sha

    def _fake_eval(best_ckpt_path: Path, val_ds, audit_loader, fingerprints):
        saved = (res_trainer.start_epoch, res_trainer.global_step, res_trainer.epochs_no_improve, list(res_trainer.history))
        bp = res_trainer.load_checkpoint(best_ckpt_path, expected_fingerprints=fingerprints, allow_resume_output_override=True)
        res_trainer.start_epoch, res_trainer.global_step, res_trainer.epochs_no_improve, res_trainer.history = saved
        return {"selected_checkpoint_path": str(best_ckpt_path), "selected_checkpoint_epoch": int(bp["epoch"]), "best_val_loss": float(bp["val_loss"]), "val_evaluation": {}}

    res_trainer.normalization_stats = fx["stats"]
    res_trainer.class_weights = fx["cw"]
    with (
        patch.object(HCTTExperimentTrainer, "_capture_checkpoint_snapshot", side_effect=_capture_and_mutate_source),
        patch.object(res_trainer, "load_verified_datasets", return_value=mock_bundle),
        patch.object(res_trainer, "prepare_v2_statistics", return_value=(fx["stats"], fx["cw"])),
        patch.object(res_trainer, "_evaluate_best_checkpoint_on_val", side_effect=_fake_eval),
    ):
        report = res_trainer.train(
            resume_from=fx["last_path"],
            auth_artifact_path=fx["res_auth_path"],
            entry_point="Research-002/scripts/train_hctt256.py",
            source_best_checkpoint=fx["best_path"],
            original_auth_artifact_path=fx["orig_auth_path"],
        )
    assert call_count["n"] == 2
    assert [h["epoch"] for h in report["history"]] == [11]


def test_incompatible_source_best_checkpoint_rejected_before_consumption(tmp_path: Path):
    fx = _setup_synthetic_resume_fixture(tmp_path)
    # Replace best.pt with a checkpoint from a different learning rate (and update auth SHA to match)
    bad_best_cfg = replace(fx["orig_cfg"], learning_rate=1e-4)
    bad_best_trainer = HCTTExperimentTrainer(train_config=bad_best_cfg, arch_config=fx["arch"], repo_root=REPO_ROOT)
    bad_best_trainer.normalization_stats = fx["stats"]
    bad_best_trainer.class_weights = fx["cw"]
    bad_best_path = tmp_path / "bad_best.pt"
    bad_best_trainer.save_checkpoint(
        bad_best_path,
        epoch=6,
        fingerprints={"train_split_sha256": fx["train_sha"], "val_split_sha256": fx["val_sha"]},
        val_loss=4.0,
    )
    bad_best_sha = hashlib.sha256(bad_best_path.read_bytes()).hexdigest()

    # Re-issue synthetic resume auth pointing to valid last.pt and incompatible bad_best.pt
    res_auth = json.loads(fx["res_auth_path"].read_text(encoding="utf-8"))
    res_auth["source_best_checkpoint_sha256"] = bad_best_sha
    res_auth["spec_sha256"] = compute_v2_integrity_sha256({k: v for k, v in res_auth.items() if k not in ("approval_status", "approver_identity", "consumed", "consumed_at_utc", "spec_sha256", "integrity_sha256")})
    from world_model_vnext.scoped_training_auth_v2 import compute_v2_resume_spec_sha256
    res_auth["spec_sha256"] = compute_v2_resume_spec_sha256(res_auth)
    res_auth["integrity_sha256"] = compute_v2_integrity_sha256(res_auth)
    fx["res_auth_path"].write_text(json.dumps(res_auth, indent=2), encoding="utf-8")

    mock_bundle = _make_mock_datasets(fx["train_sids"], fx["val_sids"], fx["train_sha"], fx["val_sha"])
    fx["res_trainer"].normalization_stats = fx["stats"]
    fx["res_trainer"].class_weights = fx["cw"]
    with (
        patch.object(fx["res_trainer"], "load_verified_datasets", return_value=mock_bundle),
        patch.object(fx["res_trainer"], "prepare_v2_statistics", return_value=(fx["stats"], fx["cw"])),
    ):
        with pytest.raises(ContractViolationError, match="config_sha256 mismatch|resume_compatibility_sha256 mismatch"):
            fx["res_trainer"].train(
                resume_from=fx["last_path"],
                auth_artifact_path=fx["res_auth_path"],
                entry_point="Research-002/scripts/train_hctt256.py",
                source_best_checkpoint=bad_best_path,
                original_auth_artifact_path=fx["orig_auth_path"],
            )
    assert json.loads(fx["res_auth_path"].read_text(encoding="utf-8"))["consumed"] is False


def test_disjoint_path_and_alias_rejection(tmp_path: Path):
    fx = _setup_synthetic_resume_fixture(tmp_path)
    src_dir = fx["last_path"].parent

    # 1. Same dir
    with pytest.raises(ContractViolationError, match="aliases or overlaps"):
        fx["res_trainer"]._assert_disjoint_resume_paths(
            source_last_ckpt=fx["last_path"],
            source_best_ckpt=fx["best_path"],
            ckpt_dir=src_dir,
            out_dir=tmp_path / "runs_ok",
        )
    # 2. Nested child dir
    with pytest.raises(ContractViolationError, match="aliases or overlaps"):
        fx["res_trainer"]._assert_disjoint_resume_paths(
            source_last_ckpt=fx["last_path"],
            source_best_ckpt=fx["best_path"],
            ckpt_dir=src_dir / "nested",
            out_dir=tmp_path / "runs_ok",
        )
    # 3. Separate source best.pt aliased by destination best.pt (via hard link if supported)
    alt_src_dir = tmp_path / "alt_src"
    alt_src_dir.mkdir()
    alt_best = alt_src_dir / "alt_best.pt"
    alt_best.write_bytes(fx["best_path"].read_bytes())
    dst_dir = tmp_path / "dst_alias"
    dst_dir.mkdir()
    try:
        os.link(alt_best, dst_dir / "best.pt")
        with pytest.raises(ContractViolationError, match="shares filesystem identity"):
            fx["res_trainer"]._assert_disjoint_resume_paths(
                source_last_ckpt=fx["last_path"],
                source_best_ckpt=alt_best,
                ckpt_dir=dst_dir,
                out_dir=tmp_path / "runs_ok",
            )
    except OSError:
        pass  # Hard links unsupported on some environments

    # 4. Valid isolated destination passes
    fx["res_trainer"]._assert_disjoint_resume_paths(
        source_last_ckpt=fx["last_path"],
        source_best_ckpt=fx["best_path"],
        ckpt_dir=tmp_path / "isolated_ckpts",
        out_dir=tmp_path / "isolated_runs",
    )


def test_atomic_staging_cleans_temp_on_failure(tmp_path: Path):
    snap = tmp_path / "snap.pt"
    snap.write_bytes(b"checkpoint-bytes")
    sha = hashlib.sha256(snap.read_bytes()).hexdigest()
    dst = tmp_path / "dst_dir" / "best.pt"
    dst.parent.mkdir()

    with pytest.raises(ContractViolationError, match="hash mismatch"):
        HCTTExperimentTrainer._atomic_stage_snapshot_no_overwrite(snap, "0" * 64, dst)
    assert not dst.exists()
    assert not list(dst.parent.glob("*.tmp"))


def test_early_stopping_enforced_before_consumption_at_patience_8_and_allows_patience_7(tmp_path: Path):
    # Patience 8 with epochs_no_improve=8 -> stops BEFORE consumption
    fx8 = _setup_synthetic_resume_fixture(tmp_path / "p8", max_epochs=40, patience=8)
    payload = torch.load(fx8["last_path"], map_location="cpu", weights_only=False)
    payload["epochs_no_improve"] = 8
    torch.save(payload, fx8["last_path"])
    new_sha = hashlib.sha256(fx8["last_path"].read_bytes()).hexdigest()
    art8 = json.loads(fx8["res_auth_path"].read_text(encoding="utf-8"))
    art8["resume_checkpoint_sha256"] = new_sha
    from world_model_vnext.scoped_training_auth_v2 import compute_v2_resume_spec_sha256
    art8["spec_sha256"] = compute_v2_resume_spec_sha256(art8)
    art8["integrity_sha256"] = compute_v2_integrity_sha256(art8)
    fx8["res_auth_path"].write_text(json.dumps(art8, indent=2), encoding="utf-8")

    mock8 = _make_mock_datasets(fx8["train_sids"], fx8["val_sids"], fx8["train_sha"], fx8["val_sha"])
    fx8["res_trainer"].normalization_stats = fx8["stats"]
    fx8["res_trainer"].class_weights = fx8["cw"]
    with (
        patch.object(fx8["res_trainer"], "load_verified_datasets", return_value=mock8),
        patch.object(fx8["res_trainer"], "prepare_v2_statistics", return_value=(fx8["stats"], fx8["cw"])),
    ):
        with pytest.raises(ContractViolationError, match="Early stopping already reached"):
            fx8["res_trainer"].train(
                resume_from=fx8["last_path"],
                auth_artifact_path=fx8["res_auth_path"],
                entry_point="Research-002/scripts/train_hctt256.py",
                source_best_checkpoint=fx8["best_path"],
                original_auth_artifact_path=fx8["orig_auth_path"],
            )
    assert json.loads(fx8["res_auth_path"].read_text(encoding="utf-8"))["consumed"] is False

    # Patience 8 with epochs_no_improve=7 -> allows epoch 11, then stops if no improvement
    fx7 = _setup_synthetic_resume_fixture(tmp_path / "p7", max_epochs=40, patience=8)
    p7 = torch.load(fx7["last_path"], map_location="cpu", weights_only=False)
    p7["epochs_no_improve"] = 7
    p7["best_val_loss"] = 1e-6  # Force no improvement at epoch 11
    torch.save(p7, fx7["last_path"])
    sha7 = hashlib.sha256(fx7["last_path"].read_bytes()).hexdigest()
    art7 = json.loads(fx7["res_auth_path"].read_text(encoding="utf-8"))
    art7["resume_checkpoint_sha256"] = sha7
    art7["spec_sha256"] = compute_v2_resume_spec_sha256(art7)
    art7["integrity_sha256"] = compute_v2_integrity_sha256(art7)
    fx7["res_auth_path"].write_text(json.dumps(art7, indent=2), encoding="utf-8")

    mock7 = _make_mock_datasets(fx7["train_sids"], fx7["val_sids"], fx7["train_sha"], fx7["val_sha"])
    fx7["res_trainer"].normalization_stats = fx7["stats"]
    fx7["res_trainer"].class_weights = fx7["cw"]
    def _fake_eval7(best_ckpt_path: Path, val_ds, audit_loader, fingerprints):
        saved = (fx7["res_trainer"].start_epoch, fx7["res_trainer"].global_step, fx7["res_trainer"].epochs_no_improve, list(fx7["res_trainer"].history))
        bp = fx7["res_trainer"].load_checkpoint(best_ckpt_path, expected_fingerprints=fingerprints, allow_resume_output_override=True)
        fx7["res_trainer"].start_epoch, fx7["res_trainer"].global_step, fx7["res_trainer"].epochs_no_improve, fx7["res_trainer"].history = saved
        return {"selected_checkpoint_path": str(best_ckpt_path), "selected_checkpoint_epoch": int(bp["epoch"]), "best_val_loss": float(bp["val_loss"]), "val_evaluation": {}}

    with (
        patch.object(fx7["res_trainer"], "load_verified_datasets", return_value=mock7),
        patch.object(fx7["res_trainer"], "prepare_v2_statistics", return_value=(fx7["stats"], fx7["cw"])),
        patch.object(fx7["res_trainer"], "_evaluate_best_checkpoint_on_val", side_effect=_fake_eval7),
    ):
        rep7 = fx7["res_trainer"].train(
            resume_from=fx7["last_path"],
            auth_artifact_path=fx7["res_auth_path"],
            entry_point="Research-002/scripts/train_hctt256.py",
            source_best_checkpoint=fx7["best_path"],
            original_auth_artifact_path=fx7["orig_auth_path"],
        )
    assert [h["epoch"] for h in rep7["history"]] == [11]


def test_resume_authorization_id_validation_and_cli_original_auth_required(tmp_path: Path):
    fx = _setup_synthetic_resume_fixture(tmp_path)
    for bad_id in ("", "   ", f" {SCOPED_V2_AUTHORIZATION_ID} ", SCOPED_V2_AUTHORIZATION_ID):
        with pytest.raises(TrainingAuthorizationError):
            generate_pending_resume_authorization_v2(
                authorization_id=bad_id,
                experiment_id=fx["res_cfg"].experiment_id,
                model_identifier=fx["arch"].model_identifier,
                original_authorization_id=SCOPED_V2_AUTHORIZATION_ID,
                original_authorization_integrity_sha256=fx["orig_auth"]["integrity_sha256"],
                resume_checkpoint_sha256=fx["last_sha"],
                source_best_checkpoint_sha256=fx["best_sha"],
                candidate_config_sha256=fx["res_cfg"].candidate_config_sha256 or "",
                resolved_runtime_config_sha256=fx["orig_trainer"].config_sha256,
                resume_compatibility_sha256=fx["res_trainer"].resume_compatibility_sha256,
                objective_version=SCOPED_V2_OBJECTIVE_VERSION,
                objective_v2_sha256=fx["res_trainer"].objective_sha256,
                task_sampler_version=SCOPED_V2_SAMPLER_VERSION,
                normalization_schema_version=SCOPED_V2_NORM_SCHEMA_VERSION,
                train_split_sha256=fx["train_sha"],
                val_split_sha256=fx["val_sha"],
                start_epoch=10,
                max_epochs=40,
                global_step=6580,
                batch_size=32,
                seed=3402026,
                output_dir=fx["res_cfg"].output_dir,
                checkpoint_dir=fx["res_cfg"].checkpoint_dir,
            )

    # CLI requires --original-auth-artifact in Experiment 2 resume mode
    with pytest.raises(ContractViolationError, match="--original-auth-artifact is required"):
        train_hctt256.main(
            [
                "--config",
                str(CAND_CFG_PATH),
                "--resume-checkpoint",
                str(fx["last_path"]),
                "--auth-artifact",
                str(fx["res_auth_path"]),
            ]
        )
    with pytest.raises(ContractViolationError, match="does not exist or is unreadable"):
        train_hctt256.main(
            [
                "--config",
                str(CAND_CFG_PATH),
                "--resume-checkpoint",
                str(fx["last_path"]),
                "--auth-artifact",
                str(fx["res_auth_path"]),
                "--original-auth-artifact",
                str(tmp_path / "missing_orig.json"),
            ]
        )


def test_historical_loss_coverage_metadata_accurate_for_full_and_legacy_history(tmp_path: Path):
    fx = _setup_synthetic_resume_fixture(tmp_path, max_epochs=11, patience=8)
    # Populate full 10-epoch history into new-format checkpoint
    p = torch.load(fx["last_path"], map_location="cpu", weights_only=False)
    p["history"] = [{"epoch": i, "lr": 3e-4, "train_loss": 1.0, "val_loss": 5.2} for i in range(1, 11)]
    p["epochs_no_improve"] = 4
    torch.save(p, fx["last_path"])
    new_sha = hashlib.sha256(fx["last_path"].read_bytes()).hexdigest()
    art = json.loads(fx["res_auth_path"].read_text(encoding="utf-8"))
    art["resume_checkpoint_sha256"] = new_sha
    from world_model_vnext.scoped_training_auth_v2 import compute_v2_resume_spec_sha256
    art["spec_sha256"] = compute_v2_resume_spec_sha256(art)
    art["integrity_sha256"] = compute_v2_integrity_sha256(art)
    fx["res_auth_path"].write_text(json.dumps(art, indent=2), encoding="utf-8")

    mock_bundle = _make_mock_datasets(fx["train_sids"], fx["val_sids"], fx["train_sha"], fx["val_sha"])
    fx["res_trainer"].normalization_stats = fx["stats"]
    fx["res_trainer"].class_weights = fx["cw"]
    def _fake_eval(best_ckpt_path: Path, val_ds, audit_loader, fingerprints):
        saved = (fx["res_trainer"].start_epoch, fx["res_trainer"].global_step, fx["res_trainer"].epochs_no_improve, list(fx["res_trainer"].history))
        bp = fx["res_trainer"].load_checkpoint(best_ckpt_path, expected_fingerprints=fingerprints, allow_resume_output_override=True)
        fx["res_trainer"].start_epoch, fx["res_trainer"].global_step, fx["res_trainer"].epochs_no_improve, fx["res_trainer"].history = saved
        return {"selected_checkpoint_path": str(best_ckpt_path), "selected_checkpoint_epoch": int(bp["epoch"]), "best_val_loss": float(bp["val_loss"]), "val_evaluation": {}}

    with (
        patch.object(fx["res_trainer"], "load_verified_datasets", return_value=mock_bundle),
        patch.object(fx["res_trainer"], "prepare_v2_statistics", return_value=(fx["stats"], fx["cw"])),
        patch.object(fx["res_trainer"], "_evaluate_best_checkpoint_on_val", side_effect=_fake_eval),
    ):
        report = fx["res_trainer"].train(
            resume_from=fx["last_path"],
            auth_artifact_path=fx["res_auth_path"],
            entry_point="Research-002/scripts/train_hctt256.py",
            source_best_checkpoint=fx["best_path"],
            original_auth_artifact_path=fx["orig_auth_path"],
        )
    assert report["resume_provenance"]["historical_loss_records_status"] == "AVAILABLE_EPOCHS_1_TO_10"
    assert [h["epoch"] for h in report["history"]] == list(range(1, 12))


def test_best_checkpoint_invalid_early_stopping_rejected_before_consumption(tmp_path: Path):
    fx = _setup_synthetic_resume_fixture(tmp_path)
    best_payload = torch.load(fx["best_path"], map_location="cpu", weights_only=False)
    best_payload.pop("epochs_no_improve", None)
    best_payload["best_epoch"] = None
    torch.save(best_payload, fx["best_path"])
    new_best_sha = hashlib.sha256(fx["best_path"].read_bytes()).hexdigest()

    from world_model_vnext.scoped_training_auth_v2 import compute_v2_resume_spec_sha256

    art = json.loads(fx["res_auth_path"].read_text(encoding="utf-8"))
    art["source_best_checkpoint_sha256"] = new_best_sha
    art["spec_sha256"] = compute_v2_resume_spec_sha256(art)
    art["integrity_sha256"] = compute_v2_integrity_sha256(art)
    fx["res_auth_path"].write_text(json.dumps(art, indent=2), encoding="utf-8")

    mock_bundle = _make_mock_datasets(fx["train_sids"], fx["val_sids"], fx["train_sha"], fx["val_sha"])
    fx["res_trainer"].normalization_stats = fx["stats"]
    fx["res_trainer"].class_weights = fx["cw"]
    with (
        patch.object(fx["res_trainer"], "load_verified_datasets", return_value=mock_bundle),
        patch.object(fx["res_trainer"], "prepare_v2_statistics", return_value=(fx["stats"], fx["cw"])),
    ):
        with pytest.raises(ContractViolationError, match="Cannot derive legacy epochs_no_improve"):
            fx["res_trainer"].train(
                resume_from=fx["last_path"],
                auth_artifact_path=fx["res_auth_path"],
                entry_point="Research-002/scripts/train_hctt256.py",
                source_best_checkpoint=fx["best_path"],
                original_auth_artifact_path=fx["orig_auth_path"],
            )
    assert json.loads(fx["res_auth_path"].read_text(encoding="utf-8"))["consumed"] is False


def test_atomic_stage_lock_recovers_dead_pid_and_refuses_active_pid(tmp_path: Path):
    import socket
    from world_model_vnext.trainer import HCTTExperimentTrainer

    snap = tmp_path / "snap.pt"
    snap.write_bytes(b"checkpoint-bytes")
    snap_sha = hashlib.sha256(b"checkpoint-bytes").hexdigest()
    dest = tmp_path / "best.pt"
    lock_path = tmp_path / ".best.pt.stage.lock"

    # 1. Stale lock from dead PID (99999999 or mocked dead) should be recovered
    lock_path.write_text(
        json.dumps({"pid": 99999999, "host": socket.gethostname(), "token": "stale"}),
        encoding="utf-8",
    )
    with patch("world_model_vnext.trainer.os.link", side_effect=OSError("cross-device")):
        with patch.object(HCTTExperimentTrainer, "_is_local_pid_alive", return_value=False):
            HCTTExperimentTrainer._atomic_stage_snapshot_no_overwrite(snap, snap_sha, dest)
    assert dest.read_bytes() == b"checkpoint-bytes"
    assert not lock_path.exists()

    # 2. Active PID lock must NOT be deleted and must fail closed
    dest2 = tmp_path / "last.pt"
    lock_path2 = tmp_path / ".last.pt.stage.lock"
    active_payload = json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "token": "active"})
    lock_path2.write_text(active_payload, encoding="utf-8")
    with patch("world_model_vnext.trainer.os.link", side_effect=OSError("cross-device")):
        with pytest.raises(ContractViolationError, match="active process"):
            HCTTExperimentTrainer._atomic_stage_snapshot_no_overwrite(snap, snap_sha, dest2)
    assert lock_path2.exists()
    assert lock_path2.read_text(encoding="utf-8") == active_payload


def test_history_coverage_counts_distinct_valid_epochs_only():
    from world_model_vnext.trainer import HCTTExperimentTrainer

    # Duplicate epochs must not inflate count
    dup_hist = [{"epoch": 1}, {"epoch": 1}, {"epoch": 2}, {"epoch": 2}]
    assert HCTTExperimentTrainer._summarize_restored_history(dup_hist, 10) == "PARTIAL_HISTORY_2_OF_10_EPOCHS"

    # Invalid, boolean, and out-of-range epochs must be ignored
    bad_hist = [{"epoch": None}, {"epoch": "1"}, {"epoch": True}, {"epoch": 0}, {"epoch": 11}, "not_a_dict"]
    assert (
        HCTTExperimentTrainer._summarize_restored_history(bad_hist, 10)
        == "UNAVAILABLE_PRIOR_TO_RESUME_EPOCH_1_TO_10"
    )

    # Complete valid epochs
    full_hist = [{"epoch": i} for i in range(1, 11)]
    assert HCTTExperimentTrainer._summarize_restored_history(full_hist, 10) == "AVAILABLE_EPOCHS_1_TO_10"
