"""Synthetic resume implementation tests for HCTT-256 Exp2 (zero production data)."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "Research-002" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_hctt256  # noqa: E402
from world_model_vnext.contracts import ContractViolationError, HCTTArchitectureConfig  # noqa: E402
from world_model_vnext.losses_v2 import HCTTObjectiveV2Config, TaskChannelStats, TrainOnlyNormalizationStats  # noqa: E402
from world_model_vnext.runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED, TrainingAuthorizationError  # noqa: E402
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
    verify_scoped_training_authorization_v2,
)
from world_model_vnext.trainer import (  # noqa: E402
    HCTTExperimentTrainer,
    HCTTTrainingConfig,
    compute_config_sha256,
    compute_resume_compatibility_sha256,
    compute_split_sha256,
)

EXP2_DIR = REPO_ROOT / "Research-002" / "experiments" / "hctt256_second_training"
CAND_CFG_PATH = EXP2_DIR / "hctt256_experiment2_config_candidate.json"


def _tiny_arch(d_model: int = 32) -> HCTTArchitectureConfig:
    return HCTTArchitectureConfig(
        d_model=d_model,
        num_layers=1,
        num_heads=d_model // 16,
        d_head=16,
        dropout=0.0,
    )


def _make_synthetic_norm_bundle(train_sids: list[str], train_sha: str) -> tuple[TrainOnlyNormalizationStats, torch.Tensor]:
    sids_sha = hashlib.sha256(json.dumps(sorted(train_sids)).encode("utf-8")).hexdigest()
    prelift = TaskChannelStats(
        task="compliant_prelift",
        source_split="train",
        train_split_sha256=train_sha,
        sample_ids_sha256=sids_sha,
        num_episodes=1,
        num_timesteps=20,
        state_dim=23,
        wrench_dim=6,
        state_mean=(0.0,) * 23,
        state_std=(1.0,) * 23,
        wrench_mean=(0.0,) * 6,
        wrench_std=(1.0,) * 6,
        mu_mean=0.3,
        mu_std=0.1,
        mass_mean=0.5,
        mass_std=0.1,
        mu_variance_sufficient=True,
        mass_variance_sufficient=True,
    )
    pih = TaskChannelStats(
        task="peg_in_hole",
        source_split="train",
        train_split_sha256=train_sha,
        sample_ids_sha256=sids_sha,
        num_episodes=1,
        num_timesteps=20,
        state_dim=15,
        wrench_dim=6,
        state_mean=(0.0,) * 15,
        state_std=(1.0,) * 15,
        wrench_mean=(0.0,) * 6,
        wrench_std=(1.0,) * 6,
        mu_mean=0.3,
        mu_std=0.1,
        mass_mean=0.35,
        mass_std=0.001,
        mu_variance_sufficient=True,
        mass_variance_sufficient=False,
    )
    stats = TrainOnlyNormalizationStats(
        source_split="train",
        train_split_sha256=train_sha,
        sample_ids_sha256=sids_sha,
        by_task={"compliant_prelift": prelift, "peg_in_hole": pih},
    )
    return stats, torch.ones(5, dtype=torch.float32)


def _make_mock_datasets(train_sids: list[str], val_sids: list[str], train_sha: str, val_sha: str):
    rng = np.random.RandomState(123)
    episodes = []
    targets = {}
    for split, sids in (("train", train_sids), ("val", val_sids)):
        for idx, sid in enumerate(sids):
            task = "compliant_prelift" if idx % 2 == 0 else "peg_in_hole"
            s_dim = 23 if task == "compliant_prelift" else 15
            a_dim = 5 if task == "compliant_prelift" else 6
            T = 20
            states = rng.randn(T, s_dim).astype(np.float32)
            wrenches = rng.randn(T, 6).astype(np.float32)
            ep = SimpleNamespace(
                sample_id=sid,
                task=task,
                states=states,
                actions=rng.randn(T, a_dim).astype(np.float32),
                next_states=states.copy(),
                wrenches=wrenches,
                next_wrenches=wrenches.copy(),
                episode_length=T,
            )
            episodes.append((split, ep))
            targets[sid] = SimpleNamespace(
                canonical_episode_id=f"canon_{sid}",
                provenance_hash=hashlib.sha256(sid.encode("utf-8")).hexdigest(),
                task=task,
                regime="nominal",
                seed=1000 + idx,
                modes=rng.randint(0, 5, size=(T,), dtype=np.int64),
                step_mu_true=np.full((T,), 0.2 + 0.1 * idx, dtype=np.float32),
                step_mass_kg=np.full((T,), 0.35 + 0.1 * idx if task == "compliant_prelift" else 0.35, dtype=np.float32),
                stratum="nominal",
            )

    def _make_ds(split_name: str):
        eps = [e for sp, e in episodes if sp == split_name]

        def iter_homogeneous_batches(batch_size: int = 2, task: str | None = None, shuffle: bool = False, seed: int = 0):
            sel = [e for e in eps if (task is None or e.task == task)]
            out = []
            for e in sel:
                a_dim = e.actions.shape[1]
                out.append(
                    {
                        "task": e.task,
                        "sample_ids": [e.sample_id],
                        "anchor_steps": [0],
                        "valid_hist_lens": [1],
                        "valid_future_lens": [20],
                        "dt_s": 0.01,
                        "hist_states": torch.from_numpy(np.repeat(e.states[:1], 10, axis=0)).unsqueeze(0),
                        "hist_prev_actions": torch.zeros((1, 10, a_dim), dtype=torch.float32),
                        "hist_wrenches": torch.from_numpy(np.repeat(e.wrenches[:1], 10, axis=0)).unsqueeze(0),
                        "hist_mask": torch.ones((1, 10), dtype=torch.bool),
                        "future_actions": torch.from_numpy(e.actions[:20]).unsqueeze(0),
                        "future_mask": torch.ones((1, 20), dtype=torch.bool),
                        "target_next_states": torch.from_numpy(e.next_states[:20]).unsqueeze(0),
                        "target_next_wrenches": torch.from_numpy(e.next_wrenches[:20]).unsqueeze(0),
                    }
                )
            return out

        return SimpleNamespace(episodes=eps, windows=[0] * len(eps), iter_homogeneous_batches=iter_homogeneous_batches)

    def get_batch_targets(sample_ids, anchor_steps, future_mask, horizon=20):
        B = len(sample_ids)
        t_modes = np.zeros((B, horizon), dtype=np.int64)
        t_mu = np.zeros((B,), dtype=np.float32)
        t_mass = np.zeros((B,), dtype=np.float32)
        strata = []
        for i, sid in enumerate(sample_ids):
            rec = targets[sid]
            t_modes[i] = rec.modes[:horizon]
            t_mu[i] = rec.step_mu_true[0]
            t_mass[i] = rec.step_mass_kg[0]
            strata.append(rec.stratum)
        return {
            "target_modes": torch.from_numpy(t_modes),
            "target_mu": torch.from_numpy(t_mu),
            "target_mass": torch.from_numpy(t_mass),
            "teacher_representations": None,
            "strata": strata,
        }

    audit_loader = SimpleNamespace(targets_by_sample_id=targets, get_batch_targets=get_batch_targets)
    fingerprints = {"train_split_sha256": train_sha, "val_split_sha256": val_sha}
    return _make_ds("train"), _make_ds("val"), audit_loader, fingerprints


def _setup_synthetic_resume_fixture(tmp_path: Path, *, max_epochs: int = 40, patience: int = 8):
    arch = _tiny_arch()
    train_sids = ["tr_0", "tr_1"]
    val_sids = ["va_0", "va_1"]
    train_sha = compute_split_sha256(train_sids)
    val_sha = compute_split_sha256(val_sids)

    base_cfg = HCTTTrainingConfig.from_json(CAND_CFG_PATH)
    src_out = str(tmp_path / "runs" / "v2_1")
    src_ckpt = str(tmp_path / "checkpoints" / "v2_1")
    orig_cfg = replace(
        base_cfg,
        device="cpu",
        epochs=max_epochs,
        early_stopping_patience=patience,
        expected_train_split_sha256=train_sha,
        expected_val_split_sha256=val_sha,
        output_dir=src_out,
        checkpoint_dir=src_ckpt,
    )
    orig_trainer = HCTTExperimentTrainer(train_config=orig_cfg, arch_config=arch, repo_root=REPO_ROOT)
    stats, cw = _make_synthetic_norm_bundle(train_sids, train_sha)
    orig_trainer.normalization_stats = stats
    orig_trainer.class_weights = cw

    # Advance optimizer & scheduler 10 epochs / 6580 steps synthetically
    for _ in range(10):
        orig_trainer.scheduler.step()
    orig_trainer.global_step = 6580
    orig_trainer.best_val_loss = 5.153099
    orig_trainer.best_epoch = 6

    fingerprints = {"train_split_sha256": train_sha, "val_split_sha256": val_sha}
    src_ckpt_dir = Path(src_ckpt)
    best_path = orig_trainer.save_checkpoint(src_ckpt_dir / "best.pt", epoch=6, fingerprints=fingerprints, val_loss=5.153099)
    last_path = orig_trainer.save_checkpoint(src_ckpt_dir / "last.pt", epoch=10, fingerprints=fingerprints, val_loss=5.361327)
    # Strip epochs_no_improve & history from legacy last.pt to verify legacy migration!
    legacy_payload = torch.load(last_path, map_location="cpu", weights_only=False)
    legacy_payload.pop("epochs_no_improve", None)
    legacy_payload.pop("history", None)
    torch.save(legacy_payload, last_path)

    best_sha = hashlib.sha256(best_path.read_bytes()).hexdigest()
    last_sha = hashlib.sha256(last_path.read_bytes()).hexdigest()

    # Synthetic consumed original authorization (never touch production auth)
    now = datetime.now(timezone.utc)
    orig_auth = {
        "authorization_id": SCOPED_V2_AUTHORIZATION_ID,
        "approval_status": APPROVED_STATUS,
        "approver_identity": "synthetic_reviewer",
        "consumed": True,
        "consumed_at_utc": (now - timedelta(hours=2)).isoformat().replace("+00:00", "Z"),
    }
    orig_auth["spec_sha256"] = compute_v2_spec_sha256(orig_auth)
    orig_auth["integrity_sha256"] = compute_v2_integrity_sha256(orig_auth)
    orig_auth_path = tmp_path / "orig_consumed_auth.json"
    orig_auth_path.write_text(json.dumps(orig_auth, indent=2), encoding="utf-8")

    # Resumed trainer pointing to isolated v2_1_resume_01 directories
    res_out = str(tmp_path / "runs" / "v2_1_resume_01")
    res_ckpt = str(tmp_path / "checkpoints" / "v2_1_resume_01")
    res_cfg = replace(orig_cfg, output_dir=res_out, checkpoint_dir=res_ckpt)
    res_trainer = HCTTExperimentTrainer(train_config=res_cfg, arch_config=arch, repo_root=REPO_ROOT)

    pending_res_auth = generate_pending_resume_authorization_v2(
        authorization_id="AUTH-HCTT256-STAGE3-EXP2-RESUME-01",
        experiment_id=res_cfg.experiment_id,
        model_identifier=arch.model_identifier,
        original_authorization_id=SCOPED_V2_AUTHORIZATION_ID,
        original_authorization_integrity_sha256=orig_auth["integrity_sha256"],
        resume_checkpoint_sha256=last_sha,
        source_best_checkpoint_sha256=best_sha,
        candidate_config_sha256=res_cfg.candidate_config_sha256 or "",
        resolved_runtime_config_sha256=orig_trainer.config_sha256,
        resume_compatibility_sha256=res_trainer.resume_compatibility_sha256,
        objective_version=SCOPED_V2_OBJECTIVE_VERSION,
        objective_v2_sha256=res_trainer.objective_sha256,
        task_sampler_version=SCOPED_V2_SAMPLER_VERSION,
        normalization_schema_version=SCOPED_V2_NORM_SCHEMA_VERSION,
        train_split_sha256=train_sha,
        val_split_sha256=val_sha,
        start_epoch=10,
        max_epochs=max_epochs,
        global_step=6580,
        batch_size=res_cfg.batch_size,
        seed=res_cfg.seed,
        output_dir=res_out,
        checkpoint_dir=res_ckpt,
        created_at_utc=now - timedelta(minutes=10),
    )
    approved_res_auth = dict(pending_res_auth)
    approved_res_auth["approval_status"] = APPROVED_STATUS
    approved_res_auth["approver_identity"] = "synthetic_reviewer"
    approved_res_auth["integrity_sha256"] = compute_v2_integrity_sha256(approved_res_auth)
    res_auth_path = tmp_path / "resume_approved_auth.json"
    res_auth_path.write_text(json.dumps(approved_res_auth, indent=2), encoding="utf-8")

    return {
        "arch": arch,
        "orig_cfg": orig_cfg,
        "res_cfg": res_cfg,
        "orig_trainer": orig_trainer,
        "res_trainer": res_trainer,
        "best_path": best_path,
        "last_path": last_path,
        "best_sha": best_sha,
        "last_sha": last_sha,
        "orig_auth": orig_auth,
        "orig_auth_path": orig_auth_path,
        "pending_res_auth": pending_res_auth,
        "res_auth_path": res_auth_path,
        "train_sids": train_sids,
        "val_sids": val_sids,
        "train_sha": train_sha,
        "val_sha": val_sha,
        "stats": stats,
        "cw": cw,
        "now": now,
    }


def test_resume_authorization_generation_and_cross_mode_rejection(tmp_path: Path):
    fx = _setup_synthetic_resume_fixture(tmp_path)
    pending = fx["pending_res_auth"]
    assert pending["approval_status"] == PENDING_STATUS
    assert pending["approver_identity"] is None
    assert pending["consumed"] is False
    assert pending["consumed_at_utc"] is None
    assert pending["resume_mode"] is True
    assert pending["remaining_epochs"] == 30
    assert pending["authorization_id"] != SCOPED_V2_AUTHORIZATION_ID

    # Fresh verifier rejects resume authorization
    with pytest.raises(TrainingAuthorizationError, match="Cross-mode violation"):
        verify_scoped_training_authorization_v2(
            fx["res_auth_path"],
            experiment_id=fx["res_cfg"].experiment_id,
            model_identifier=fx["arch"].model_identifier,
            resolved_runtime_config_sha256=fx["orig_trainer"].config_sha256,
            parent_checkpoint_sha256=fx["res_cfg"].parent_checkpoint_sha256,
            train_split_sha256=fx["train_sha"],
            val_split_sha256=fx["val_sha"],
            epochs=fx["res_cfg"].epochs,
            batch_size=fx["res_cfg"].batch_size,
            seed=fx["res_cfg"].seed,
            objective_sha256=fx["res_trainer"].objective_sha256,
            output_dir=fx["res_cfg"].output_dir,
            checkpoint_dir=fx["res_cfg"].checkpoint_dir,
            entry_point="Research-002/scripts/train_hctt256.py",
            candidate_config_sha256=fx["res_cfg"].candidate_config_sha256,
        )

    # Resume verifier rejects fresh authorization
    fresh_art = {
        "authorization_id": "AUTH-SYNTH-FRESH",
        "experiment_id": fx["res_cfg"].experiment_id,
        "model_identifier": fx["arch"].model_identifier,
        "candidate_config_sha256": fx["res_cfg"].candidate_config_sha256,
        "resolved_runtime_config_sha256": fx["orig_trainer"].config_sha256,
        "parent_checkpoint_sha256": fx["res_cfg"].parent_checkpoint_sha256,
        "train_split_sha256": fx["train_sha"],
        "val_split_sha256": fx["val_sha"],
        "max_epochs": 40,
        "batch_size": 32,
        "seed": 3402026,
        "objective_version": SCOPED_V2_OBJECTIVE_VERSION,
        "objective_v2_sha256": fx["res_trainer"].objective_sha256,
        "task_sampler_version": SCOPED_V2_SAMPLER_VERSION,
        "normalization_schema_version": SCOPED_V2_NORM_SCHEMA_VERSION,
        "output_dir": fx["res_cfg"].output_dir,
        "checkpoint_dir": fx["res_cfg"].checkpoint_dir,
        "permitted_entry_point": "Research-002/scripts/train_hctt256.py",
        "approval_status": APPROVED_STATUS,
        "approver_identity": "synthetic_reviewer",
        "created_at_utc": (fx["now"] - timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
        "expires_at_utc": (fx["now"] + timedelta(days=1)).isoformat().replace("+00:00", "Z"),
        "single_run_only": True,
        "consumed": False,
        "consumed_at_utc": None,
    }
    fresh_art["spec_sha256"] = compute_v2_spec_sha256(fresh_art)
    fresh_art["integrity_sha256"] = compute_v2_integrity_sha256(fresh_art)
    fresh_p = tmp_path / "fresh_auth.json"
    fresh_p.write_text(json.dumps(fresh_art), encoding="utf-8")

    with pytest.raises(TrainingAuthorizationError, match="Cross-mode violation"):
        verify_scoped_resume_authorization_v2(
            fresh_p,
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
            start_epoch=10,
            max_epochs=40,
            global_step=6580,
            batch_size=32,
            seed=3402026,
            output_dir=fx["res_cfg"].output_dir,
            checkpoint_dir=fx["res_cfg"].checkpoint_dir,
            entry_point="Research-002/scripts/train_hctt256.py",
        )


def test_resume_config_compatibility_allows_dirs_and_rejects_semantic_changes(tmp_path: Path):
    fx = _setup_synthetic_resume_fixture(tmp_path)
    res_trainer = fx["res_trainer"]
    res_trainer.normalization_stats = fx["stats"]
    res_trainer.class_weights = fx["cw"]

    # Directory-only difference passes resume compatibility
    payload = res_trainer.load_checkpoint(
        fx["last_path"],
        expected_fingerprints={"train_split_sha256": fx["train_sha"], "val_split_sha256": fx["val_sha"]},
        allow_resume_output_override=True,
        expected_source_config_sha256=fx["orig_trainer"].config_sha256,
    )
    assert payload["epoch"] == 10
    assert res_trainer.epochs_no_improve == 4  # 10 - 6

    # Any training-semantic change must be rejected
    for bad_kwargs in (
        {"learning_rate": 1e-4},
        {"batch_size": 16},
        {"seed": 999},
        {"expected_train_split_sha256": "a" * 64},
        {"objective_v2_config": {**(fx["res_cfg"].objective_v2_config or {}), "focal_gamma": 3.0}},
    ):
        bad_cfg = replace(fx["res_cfg"], **bad_kwargs)
        bad_trainer = HCTTExperimentTrainer(train_config=bad_cfg, arch_config=fx["arch"], repo_root=REPO_ROOT)
        bad_trainer.normalization_stats = fx["stats"]
        bad_trainer.class_weights = fx["cw"]
        with pytest.raises(ContractViolationError):
            bad_trainer.load_checkpoint(fx["last_path"], allow_resume_output_override=True)

    # Architecture change rejected
    bad_arch_trainer = HCTTExperimentTrainer(train_config=fx["res_cfg"], arch_config=_tiny_arch(64), repo_root=REPO_ROOT)
    bad_arch_trainer.normalization_stats = fx["stats"]
    bad_arch_trainer.class_weights = fx["cw"]
    with pytest.raises(ContractViolationError):
        bad_arch_trainer.load_checkpoint(fx["last_path"], allow_resume_output_override=True)


def test_end_to_end_synthetic_resume_continuation_early_stopping_and_isolation(tmp_path: Path):
    # max_epochs=13, start_epoch=10 -> epochs 11, 12, 13 (3 remaining epochs); patience=8
    fx = _setup_synthetic_resume_fixture(tmp_path, max_epochs=13, patience=8)
    res_trainer = fx["res_trainer"]
    mock_bundle = _make_mock_datasets(fx["train_sids"], fx["val_sids"], fx["train_sha"], fx["val_sha"])

    def _fake_eval(best_ckpt_path: Path, val_ds, audit_loader, fingerprints):
        saved = (res_trainer.start_epoch, res_trainer.global_step, res_trainer.epochs_no_improve, list(res_trainer.history))
        bp = res_trainer.load_checkpoint(
            best_ckpt_path,
            expected_fingerprints=fingerprints,
            allow_resume_output_override=True,
        )
        res_trainer.start_epoch, res_trainer.global_step, res_trainer.epochs_no_improve, res_trainer.history = saved
        return {"selected_checkpoint_path": str(best_ckpt_path), "selected_checkpoint_epoch": int(bp["epoch"]), "best_val_loss": float(bp["val_loss"]), "val_evaluation": {}}

    with (
        patch.object(res_trainer, "load_verified_datasets", return_value=mock_bundle),
        patch.object(res_trainer, "prepare_v2_statistics", return_value=(fx["stats"], fx["cw"])),
        patch.object(res_trainer, "_evaluate_best_checkpoint_on_val", side_effect=_fake_eval),
    ):
        res_trainer.normalization_stats = fx["stats"]
        res_trainer.class_weights = fx["cw"]
        report = res_trainer.train(
            resume_from=fx["last_path"],
            auth_artifact_path=fx["res_auth_path"],
            entry_point="Research-002/scripts/train_hctt256.py",
            source_best_checkpoint=fx["best_path"],
            original_auth_artifact_path=fx["orig_auth_path"],
            original_authorization_id=SCOPED_V2_AUTHORIZATION_ID,
            original_authorization_integrity_sha256=fx["orig_auth"]["integrity_sha256"],
            resume_run_id="exp2_resume_01_test",
        )

    # Continued at epoch 11..13 (no epoch-10 replay!)
    assert [h["epoch"] for h in report["history"]] == [11, 12, 13]
    assert report["resume_provenance"]["start_epoch"] == 11
    assert report["resume_provenance"]["initial_global_step"] == 6580
    assert report["resume_provenance"]["initial_best_epoch"] == 6
    assert report["resume_provenance"]["historical_loss_records_status"] == "UNAVAILABLE_PRIOR_TO_RESUME_EPOCH_1_TO_10"
    assert res_trainer.global_step > 6580

    # Source checkpoints untouched
    assert hashlib.sha256(fx["best_path"].read_bytes()).hexdigest() == fx["best_sha"]
    assert hashlib.sha256(fx["last_path"].read_bytes()).hexdigest() == fx["last_sha"]

    # New resume checkpoints isolated and persist early_stopping + history
    res_last = torch.load(Path(fx["res_cfg"].checkpoint_dir) / "last.pt", map_location="cpu", weights_only=False)
    assert res_last["epoch"] == 13
    assert "epochs_no_improve" in res_last
    assert len(res_last["history"]) == 3
    assert res_last["source_authorization_id"] == "AUTH-HCTT256-STAGE3-EXP2-RESUME-01"
    assert res_last["run_id"] == "exp2_resume_01_test"

    # Resume authorization consumed once
    post_auth = json.loads(fx["res_auth_path"].read_text(encoding="utf-8"))
    assert post_auth["consumed"] is True
    with pytest.raises(TrainingAuthorizationError, match="already been consumed"):
        mark_authorization_v2_consumed(
            fx["res_auth_path"],
            expected_spec_sha256=post_auth["spec_sha256"],
            expected_integrity_sha256=post_auth["integrity_sha256"],
        )


def test_pre_consumption_failure_leaves_resume_auth_unconsumed_and_concurrent_race(tmp_path: Path):
    fx = _setup_synthetic_resume_fixture(tmp_path)
    # Wrong resume_checkpoint_sha256 rejects BEFORE consumption
    bad_last = tmp_path / "wrong_last.pt"
    bad_last.write_bytes(b"corrupt")
    with pytest.raises(TrainingAuthorizationError, match="resume_checkpoint_sha256"):
        fx["res_trainer"].train(
            resume_from=bad_last,
            auth_artifact_path=fx["res_auth_path"],
            entry_point="Research-002/scripts/train_hctt256.py",
            source_best_checkpoint=fx["best_path"],
            original_auth_artifact_path=fx["orig_auth_path"],
        )
    assert json.loads(fx["res_auth_path"].read_text(encoding="utf-8"))["consumed"] is False

    # Concurrent consumer race allows exactly one consumer
    auth_art = json.loads(fx["res_auth_path"].read_text(encoding="utf-8"))
    barrier = threading.Barrier(2)
    outcomes: list[str] = []
    lk = threading.Lock()

    def _race():
        barrier.wait()
        try:
            mark_authorization_v2_consumed(
                fx["res_auth_path"],
                expected_spec_sha256=auth_art["spec_sha256"],
                expected_integrity_sha256=auth_art["integrity_sha256"],
                now_utc=fx["now"],
            )
            res = "OK"
        except TrainingAuthorizationError:
            res = "REJECT"
        with lk:
            outcomes.append(res)

    t1, t2 = threading.Thread(target=_race), threading.Thread(target=_race)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert sorted(outcomes) == ["OK", "REJECT"]


def test_cli_rejects_output_override_without_resume(tmp_path: Path):
    with pytest.raises(ContractViolationError, match="only permitted in resume mode"):
        train_hctt256.main(
            [
                "--config",
                str(CAND_CFG_PATH),
                "--output-dir",
                str(tmp_path / "runs"),
            ]
        )
