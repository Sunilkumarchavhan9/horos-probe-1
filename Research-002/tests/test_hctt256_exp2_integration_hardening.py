"""Synthetic integration-hardening tests for HCTT-256 Experiment 2 (zero production data)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from world_model_vnext.contracts import ContractViolationError, HCTTArchitectureConfig, LOCKED_HCTT_CONFIG
from world_model_vnext.evaluator import HCTTReadOnlyEvaluator
from world_model_vnext.hctt import HCTTWorldModel
from world_model_vnext.losses_v2 import (
    HCTTObjectiveV2Config,
    compute_train_only_class_weights,
)
from world_model_vnext.runner import EXECUTION_AUTHORIZED, TRAINING_PERMITTED, TrainingAuthorizationError
from world_model_vnext.scoped_training_auth_v2 import (
    APPROVED_STATUS,
    PENDING_STATUS,
    compute_v2_integrity_sha256,
    verify_scoped_training_authorization_v2,
)
from world_model_vnext.trainer import (
    HCTTExperimentTrainer,
    HCTTTrainingConfig,
    compute_config_sha256,
    compute_split_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP2_DIR = REPO_ROOT / "Research-002" / "experiments" / "hctt256_second_training"
CAND_CFG_PATH = EXP2_DIR / "hctt256_experiment2_config_candidate.json"
V2_AUTH_PATH = EXP2_DIR / "hctt256_experiment2_scoped_training_authorization.json"


def _make_mock_verified_datasets():
    rng = np.random.RandomState(2026)
    episodes = []
    targets = {}
    train_sids = []
    val_sids = []
    for split, prefix, count in (("train", "tr", 4), ("val", "va", 2)):
        for idx in range(count):
            task = "compliant_prelift" if idx % 2 == 0 else "peg_in_hole"
            s_dim = 23 if task == "compliant_prelift" else 15
            a_dim = 5 if task == "compliant_prelift" else 6
            T = 20 if task == "compliant_prelift" else 30
            sid = f"{prefix}_{idx:03d}"
            (train_sids if split == "train" else val_sids).append(sid)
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
                seed=1000 + (0 if split == "train" else 100) + idx,
                modes=rng.randint(0, 5, size=(T,), dtype=np.int64),
                step_mu_true=np.full((T,), 0.2 + 0.1 * idx, dtype=np.float32),
                step_mass_kg=np.full((T,), 0.35 + 0.1 * idx if task == "compliant_prelift" else 0.35, dtype=np.float32),
                stratum="nominal" if idx == 0 else "probe",
            )

    def _make_ds(split_name: str):
        eps = [e for sp, e in episodes if sp == split_name]

        def iter_homogeneous_batches(batch_size: int = 2, task: str | None = None, shuffle: bool = False, seed: int = 0):
            sel = [e for e in eps if (task is None or e.task == task)]
            batches = []
            for t_name in sorted({e.task for e in sel}):
                sub = [e for e in sel if e.task == t_name]
                for e in sub:
                    s_dim = e.states.shape[1]
                    a_dim = e.actions.shape[1]
                    batches.append(
                        {
                            "task": t_name,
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
            return batches

        class _MockDs:
            def __init__(self, ep_list):
                self.episodes = ep_list
                self.windows = [0] * (len(ep_list) * 20)
                self.iter_homogeneous_batches = iter_homogeneous_batches

            def __len__(self) -> int:
                return len(self.episodes)

        return _MockDs(eps)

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

    train_ds = _make_ds("train")
    val_ds = _make_ds("val")
    audit = SimpleNamespace(
        targets_by_sample_id=targets,
        get_batch_targets=get_batch_targets,
        assert_evaluation_eligible=lambda: None,
    )
    train_sha = compute_split_sha256(train_sids)
    val_sha = compute_split_sha256(val_sids)
    fp = {"train_split_sha256": train_sha, "val_split_sha256": val_sha, "calib_split_sha256": "calib_sha_mock"}
    return train_ds, val_ds, audit, fp


def test_1_2_3_nested_v2_config_parsing_and_path_isolation(tmp_path: Path) -> None:
    cfg = HCTTTrainingConfig.from_json(CAND_CFG_PATH)
    assert cfg.objective_version == "v2"
    assert cfg.task_sampling_strategy == "oversample_smaller"
    assert cfg.output_dir == "Research-002/experiments/hctt256_second_training/runs/v2_1"
    assert cfg.checkpoint_dir == "Research-002/experiments/hctt256_second_training/checkpoints/v2_1"
    assert cfg.objective_v2_config is not None
    assert cfg.objective_v2_config["objective_version"] == "hctt256_objective_v2.1"

    # Reject missing nested sections
    bad_cfg = tmp_path / "bad_v2.json"
    bad_cfg.write_text(json.dumps({"experiment_id": "exp2", "objective_version": "v2"}), encoding="utf-8")
    with pytest.raises(ContractViolationError, match="missing required section"):
        HCTTTrainingConfig.from_json(bad_cfg)

    # Reject overlapping v1 paths for v2
    with pytest.raises(ContractViolationError, match="isolated from hctt256_first_training"):
        HCTTTrainingConfig(
            experiment_id="hctt256_stage3_exp2_objective_v2_1",
            objective_version="v2",
            output_dir="Research-002/experiments/hctt256_first_training/runs/v1",
        )

    # Verify v1 config still resolves to original paths & SHA-256
    v1_cfg = HCTTTrainingConfig.from_json(
        REPO_ROOT / "Research-002" / "experiments" / "hctt256_first_training" / "hctt256_training_config.json"
    )
    assert v1_cfg.output_dir == "Research-002/experiments/hctt256_first_training/runs/v1"
    assert v1_cfg.checkpoint_dir == "Research-002/experiments/hctt256_first_training/checkpoints/v1"
    assert compute_config_sha256(v1_cfg, LOCKED_HCTT_CONFIG) == "7dcf97249f3ffeaa9855588e9148e14162a6a5d0a7fdaa53debf3770f1f5e11f"


def test_4_5_parent_initialization_sha256_and_weights_only(tmp_path: Path) -> None:
    parent_model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    with torch.no_grad():
        for p in parent_model.parameters():
            p.fill_(0.1234)
            break
    parent_ckpt = tmp_path / "parent_best.pt"
    torch.save(
        {
            "arch_config": HCTTArchitectureConfig().__dict__,
            "model_state_dict": parent_model.state_dict(),
            "epoch": 39,
            "global_step": 21372,
            "optimizer_state_dict": {"stale": True},
        },
        parent_ckpt,
    )
    parent_sha = hashlib.sha256(parent_ckpt.read_bytes()).hexdigest()

    v2_cfg = HCTTTrainingConfig(
        experiment_id="hctt256_stage3_exp2_objective_v2_1",
        objective_version="v2",
        task_sampling_strategy="oversample_smaller",
        objective_v2_config=HCTTObjectiveV2Config().to_dict(),
        output_dir=str(tmp_path / "runs"),
        checkpoint_dir=str(tmp_path / "ckpts"),
        parent_checkpoint_sha256=parent_sha,
    )
    trainer = HCTTExperimentTrainer(train_config=v2_cfg, repo_root=REPO_ROOT)
    random.seed(999)
    before_py = random.random()
    random.seed(999)

    loaded_sha = trainer.initialize_from_parent_checkpoint(parent_ckpt)
    assert loaded_sha == parent_sha
    assert trainer.start_epoch == 0
    assert trainer.global_step == 0
    assert random.random() == pytest.approx(before_py)  # RNG not overwritten by parent
    first_param = next(trainer.model.parameters())
    assert torch.allclose(first_param, torch.full_like(first_param, 0.1234))

    # Wrong parent SHA-256 rejected
    with pytest.raises(ContractViolationError, match="Parent checkpoint SHA-256 mismatch"):
        trainer.initialize_from_parent_checkpoint(parent_ckpt, expected_sha256="0" * 64)

    # Incompatible architecture rejected
    bad_arch_ckpt = tmp_path / "bad_arch.pt"
    torch.save(
        {
            "arch_config": {**HCTTArchitectureConfig().__dict__, "d_model": 128, "d_head": 16},
            "model_state_dict": parent_model.state_dict(),
        },
        bad_arch_ckpt,
    )
    bad_sha = hashlib.sha256(bad_arch_ckpt.read_bytes()).hexdigest()
    with pytest.raises(ContractViolationError, match="incompatible"):
        trainer.initialize_from_parent_checkpoint(bad_arch_ckpt, expected_sha256=bad_sha)


def test_6_7_8_9_10_v2_checkpoint_fingerprints_and_resume(tmp_path: Path) -> None:
    train_ds, _, audit, fp = _make_mock_verified_datasets()
    cfg = HCTTTrainingConfig(
        experiment_id="hctt256_stage3_exp2_objective_v2_1",
        objective_version="v2",
        task_sampling_strategy="oversample_smaller",
        objective_v2_config=HCTTObjectiveV2Config().to_dict(),
        output_dir=str(tmp_path / "runs"),
        checkpoint_dir=str(tmp_path / "ckpts"),
        expected_train_split_sha256=fp["train_split_sha256"],
        expected_val_split_sha256=fp["val_split_sha256"],
    )
    trainer = HCTTExperimentTrainer(train_config=cfg, repo_root=REPO_ROOT)

    # Refuses save before normalization_stats & class_weights are prepared
    with pytest.raises(ContractViolationError, match="before normalization_stats and class_weights"):
        trainer.save_checkpoint(tmp_path / "fail.pt", epoch=1, fingerprints=fp, val_loss=1.0)

    trainer.prepare_v2_statistics(train_ds=train_ds, audit_loader=audit)
    ckpt_path = trainer.save_checkpoint(tmp_path / "v2.pt", epoch=2, fingerprints=fp, val_loss=1.5)

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for req_fp in (
        "config_sha256",
        "objective_sha256",
        "arch_config_sha256",
        "task_sampler_sha256",
        "normalization_stats_sha256",
        "class_weights_sha256",
    ):
        assert req_fp in payload and payload[req_fp] is not None

    # Exact restore succeeds
    resumed = HCTTExperimentTrainer(train_config=cfg, repo_root=REPO_ROOT)
    resumed.prepare_v2_statistics(train_ds=train_ds, audit_loader=audit)
    resumed.load_checkpoint(ckpt_path, expected_fingerprints=fp)
    assert resumed.start_epoch == 2

    # Tampered class_weights_sha256 rejected
    bad_ckpt = tmp_path / "bad_cw.pt"
    payload["class_weights_sha256"] = "deadbeef"
    torch.save(payload, bad_ckpt)
    with pytest.raises(ContractViolationError, match="class_weights_sha256"):
        resumed.load_checkpoint(bad_ckpt, expected_fingerprints=fp)


def test_11_v2_preflight_executes_v2_objective_with_mocked_data(tmp_path: Path) -> None:
    train_ds, val_ds, audit, fp = _make_mock_verified_datasets()
    cfg = HCTTTrainingConfig(
        experiment_id="hctt256_stage3_exp2_objective_v2_1",
        objective_version="v2",
        task_sampling_strategy="oversample_smaller",
        objective_v2_config=HCTTObjectiveV2Config().to_dict(),
        output_dir=str(tmp_path / "runs"),
        checkpoint_dir=str(tmp_path / "ckpts"),
        expected_train_split_sha256=fp["train_split_sha256"],
        expected_val_split_sha256=fp["val_split_sha256"],
    )
    trainer = HCTTExperimentTrainer(train_config=cfg, repo_root=REPO_ROOT)
    with patch.object(trainer, "load_verified_datasets", return_value=(train_ds, val_ds, audit, fp)):
        summary = trainer.preflight_verify()

    assert summary["preflight_ok"] is True
    assert summary["objective_version"] == "v2"
    assert summary["sampler_summary"]["task_update_ratio"] == pytest.approx(1.0)
    assert "state_dynamics" in summary["sample_no_grad_losses"]["compliant_prelift"]["components"]


def test_12_binding_class_weight_cap_redistribution() -> None:
    w1 = compute_train_only_class_weights([1, 2, 20, 0, 0], source_split="train", cap=1.25)
    w2 = compute_train_only_class_weights([1, 2, 20, 0, 0], source_split="train", cap=1.25)
    assert torch.allclose(w1, w2)
    assert float(w1[3].item()) == 0.0 and float(w1[4].item()) == 0.0
    assert float(w1.max().item()) <= 1.25
    assert float(w1[:3].mean().item()) == pytest.approx(1.0, abs=1e-4)

    with pytest.raises(ContractViolationError):
        compute_train_only_class_weights([1, 2, 20], source_split="train", cap=0.9)


def test_13_evaluator_separates_v1_and_v2_uncertainty_metrics() -> None:
    _, val_ds, audit, _ = _make_mock_verified_datasets()
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    ev = HCTTReadOnlyEvaluator(audit)
    # Build minimal mock normalization stats for val_ds
    train_ds, _, _, fp = _make_mock_verified_datasets()
    cfg = HCTTTrainingConfig(
        experiment_id="hctt256_stage3_exp2_objective_v2_1",
        objective_version="v2",
        task_sampling_strategy="oversample_smaller",
        objective_v2_config=HCTTObjectiveV2Config().to_dict(),
        output_dir="Research-002/experiments/hctt256_second_training/runs/v2_1",
        checkpoint_dir="Research-002/experiments/hctt256_second_training/checkpoints/v2_1",
        expected_train_split_sha256=fp["train_split_sha256"],
        expected_val_split_sha256=fp["val_split_sha256"],
    )
    trainer = HCTTExperimentTrainer(train_config=cfg, repo_root=REPO_ROOT)
    stats, _ = trainer.prepare_v2_statistics(train_ds=train_ds, audit_loader=audit)

    report = ev.evaluate_hctt(model, val_ds, batch_size=1, bootstrap_replicates=50, normalization_stats=stats)
    assert "ood_auroc" in report and report["ood_metric_used"] == "legacy_v1_pred_uncertainty_total_step1"
    v2u = report["v2_uncertainty_metrics"]
    assert v2u["epistemic_calibration_status"] == "UNCALIBRATED_PREDICTIVE_VARIANCE_ONLY"
    assert "state_uncertainty_physical" in v2u and "wrench_uncertainty_physical" in v2u
    assert "state_uncertainty_normalized" in v2u and "wrench_uncertainty_normalized" in v2u


def test_14_v2_scoped_authorization_isolation_and_pending_status(tmp_path: Path) -> None:
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0

    auth_data = json.loads(V2_AUTH_PATH.read_text(encoding="utf-8"))
    assert auth_data["approval_status"] == PENDING_STATUS
    assert auth_data["approver_identity"] is None
    assert auth_data["consumed"] is False

    cfg = HCTTTrainingConfig.from_json(CAND_CFG_PATH)
    trainer = HCTTExperimentTrainer(train_config=cfg, repo_root=REPO_ROOT)
    with pytest.raises(TrainingAuthorizationError, match="not approved"):
        trainer.train(auth_artifact_path=V2_AUTH_PATH)

    # Approved copy in tmp_path verifies exact bindings and rejects mismatches
    approved = dict(auth_data)
    approved["approval_status"] = APPROVED_STATUS
    approved["approver_identity"] = "human_reviewer_test"
    approved["integrity_sha256"] = compute_v2_integrity_sha256(approved)
    app_path = tmp_path / "v2_approved.json"
    app_path.write_text(json.dumps(approved, indent=2), encoding="utf-8")

    now = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)
    verify_scoped_training_authorization_v2(
        app_path,
        experiment_id=cfg.experiment_id,
        model_identifier=LOCKED_HCTT_CONFIG.model_identifier,
        resolved_runtime_config_sha256=trainer.config_sha256,
        parent_checkpoint_sha256=cfg.parent_checkpoint_sha256,
        train_split_sha256=cfg.expected_train_split_sha256,
        val_split_sha256=cfg.expected_val_split_sha256,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        objective_sha256=trainer.objective_sha256,
        output_dir=cfg.output_dir,
        checkpoint_dir=cfg.checkpoint_dir,
        entry_point="Research-002/scripts/train_hctt256.py",
        candidate_config_sha256=cfg.candidate_config_sha256,
        now_utc=now,
    )

    with pytest.raises(TrainingAuthorizationError, match="resolved_runtime_config_sha256"):
        verify_scoped_training_authorization_v2(
            app_path,
            experiment_id=cfg.experiment_id,
            model_identifier=LOCKED_HCTT_CONFIG.model_identifier,
            resolved_runtime_config_sha256="bad_sha",
            parent_checkpoint_sha256=cfg.parent_checkpoint_sha256,
            train_split_sha256=cfg.expected_train_split_sha256,
            val_split_sha256=cfg.expected_val_split_sha256,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
            objective_sha256=trainer.objective_sha256,
            output_dir=cfg.output_dir,
            checkpoint_dir=cfg.checkpoint_dir,
            entry_point="Research-002/scripts/train_hctt256.py",
            candidate_config_sha256=cfg.candidate_config_sha256,
            now_utc=now,
        )
