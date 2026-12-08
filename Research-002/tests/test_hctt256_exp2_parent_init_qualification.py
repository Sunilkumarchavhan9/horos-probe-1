"""Synthetic qualification tests for HCTT-256 Experiment 2 parent-initialized preflight (zero production data)."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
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
from world_model_vnext.hctt import HCTTWorldModel  # noqa: E402
from world_model_vnext.trainer import HCTTExperimentTrainer, HCTTTrainingConfig, compute_split_sha256  # noqa: E402

EXP2_DIR = REPO_ROOT / "Research-002" / "experiments" / "hctt256_second_training"
CAND_CFG_PATH = EXP2_DIR / "hctt256_experiment2_config_candidate.json"


def _make_tiny_arch(d_model: int = 32) -> HCTTArchitectureConfig:
    return HCTTArchitectureConfig(
        d_model=d_model,
        num_layers=1,
        num_heads=d_model // 16,
        d_head=16,
        dropout=0.0,
    )


def _make_mock_verified_datasets(train_sha: str):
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
            # Force channel 0 of compliant_prelift states to be constant so it hits min_channel_std floor
            if split == "train" and task == "compliant_prelift":
                states[:, 0] = 1.0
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
    audit_loader = SimpleNamespace(targets_by_sample_id=targets, get_batch_targets=get_batch_targets)
    fingerprints = {
        "train_split_sha256": train_sha,
        "val_split_sha256": compute_split_sha256(val_sids),
        "calib_split_sha256": "0" * 64,
        "accepted_manifest_sha256": "1" * 64,
        "audit_manifest_sha256": "2" * 64,
    }
    return train_ds, val_ds, audit_loader, fingerprints


def _make_synthetic_parent_ckpt(tmp_path: Path, arch: HCTTArchitectureConfig, *, name: str = "parent_best.pt"):
    torch.manual_seed(999)
    model = HCTTWorldModel(arch)
    # Use deterministic non-default weights so we can verify weights-only loading
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.0123)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.5, total_iters=2)
    opt.step()
    sched.step()
    ckpt_path = tmp_path / name
    torch.save(
        {
            "arch_config": asdict(arch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": sched.state_dict(),
            "epoch": 39,
            "global_step": 12345,
        },
        ckpt_path,
    )
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    return ckpt_path, sha, {k: v.clone() for k, v in model.state_dict().items()}


def _make_exp2_trainer(tmp_path: Path, arch: HCTTArchitectureConfig, parent_sha: str, train_sha: str) -> HCTTExperimentTrainer:
    base_cfg = HCTTTrainingConfig.from_json(CAND_CFG_PATH)
    cfg_dict = base_cfg.to_dict()
    cfg_dict["device"] = "cpu"
    cfg_dict["parent_checkpoint_sha256"] = parent_sha
    cfg_dict["expected_train_split_sha256"] = train_sha
    cfg_dict["output_dir"] = str(tmp_path / "exp2_runs")
    cfg_dict["checkpoint_dir"] = str(tmp_path / "exp2_ckpts")
    cfg = HCTTTrainingConfig(**cfg_dict)
    return HCTTExperimentTrainer(train_config=cfg, arch_config=arch, repo_root=REPO_ROOT)


def test_parent_init_preflight_weights_only_and_state_preservation(tmp_path: Path):
    arch = _make_tiny_arch()
    ckpt_path, parent_sha, expected_weights = _make_synthetic_parent_ckpt(tmp_path, arch)
    train_sids = [f"tr_{i:03d}" for i in range(4)]
    train_sha = compute_split_sha256(train_sids)
    trainer = _make_exp2_trainer(tmp_path, arch, parent_sha, train_sha)

    opt_before = json.dumps(trainer.optimizer.state_dict(), sort_keys=True, default=str)
    sched_before = json.dumps(trainer.scheduler.state_dict(), sort_keys=True, default=str)
    epoch_before = trainer.start_epoch
    step_before = trainer.global_step

    py_rng_before = random.getstate()
    np_rng_before = np.random.get_state()[1].copy()
    torch_rng_before = torch.get_rng_state().clone()

    # Direct initialize_from_parent_checkpoint must preserve RNG, optimizer, scheduler, epoch, step
    loaded_sha = trainer.initialize_from_parent_checkpoint(ckpt_path)
    assert loaded_sha == parent_sha
    assert random.getstate() == py_rng_before
    assert np.array_equal(np.random.get_state()[1], np_rng_before)
    assert torch.equal(torch.get_rng_state(), torch_rng_before)

    mock_bundle = _make_mock_verified_datasets(train_sha)
    with patch.object(trainer, "load_verified_datasets", return_value=mock_bundle):
        summary = trainer.preflight_verify(initialize_from=ckpt_path)

    assert summary["preflight_ok"] is True
    assert summary["initialization_status"] == "parent_initialized"
    assert summary["parent_checkpoint_sha256"] == parent_sha
    assert summary["is_random_init_smoke_test"] is False
    assert summary["smoke_test_label"] == "parent_initialized_qualification"

    # Weights match parent checkpoint exactly; zero grads; optimizer/scheduler/epoch/step untouched
    for k, v in trainer.model.state_dict().items():
        torch.testing.assert_close(v, expected_weights[k], rtol=0.0, atol=0.0, equal_nan=True)
    for p in trainer.model.parameters():
        assert p.grad is None
    assert json.dumps(trainer.optimizer.state_dict(), sort_keys=True, default=str) == opt_before
    assert json.dumps(trainer.scheduler.state_dict(), sort_keys=True, default=str) == sched_before
    assert trainer.start_epoch == epoch_before == 0
    assert trainer.global_step == step_before == 0

    # No checkpoints or run artifacts written
    assert not (tmp_path / "exp2_ckpts").exists()
    assert not (tmp_path / "exp2_runs").exists()


def test_parent_init_rejects_bad_sha256_and_incompatible_arch(tmp_path: Path):
    arch = _make_tiny_arch(d_model=32)
    ckpt_path, parent_sha, _ = _make_synthetic_parent_ckpt(tmp_path, arch)
    train_sha = compute_split_sha256([f"tr_{i:03d}" for i in range(4)])

    bad_sha_trainer = _make_exp2_trainer(tmp_path, arch, "f" * 64, train_sha)
    with pytest.raises(ContractViolationError, match="SHA-256 mismatch"):
        bad_sha_trainer.preflight_verify(initialize_from=ckpt_path)

    other_arch = _make_tiny_arch(d_model=64)
    wrong_arch_trainer = _make_exp2_trainer(tmp_path, other_arch, parent_sha, train_sha)
    with pytest.raises(ContractViolationError, match="architecture incompatible"):
        wrong_arch_trainer.preflight_verify(initialize_from=ckpt_path)


def test_preflight_random_init_labeling_and_val_smoke_diagnostics(tmp_path: Path):
    arch = _make_tiny_arch()
    train_sha = compute_split_sha256([f"tr_{i:03d}" for i in range(4)])
    trainer = _make_exp2_trainer(tmp_path, arch, "0" * 64, train_sha)
    mock_bundle = _make_mock_verified_datasets(train_sha)

    with patch.object(trainer, "load_verified_datasets", return_value=mock_bundle):
        summary = trainer.preflight_verify()

    assert summary["initialization_status"] == "random_initialized"
    assert summary["parent_checkpoint_sha256"] is None
    assert summary["is_random_init_smoke_test"] is True
    assert summary["smoke_test_label"] == "SMOKE_TEST_ONLY_RANDOM_INIT"
    assert summary["validation_smoke_test_scope"] == "single_homogeneous_batch_per_task_only_not_full_validation_eval"

    for split_key in ("train_no_grad_losses", "val_no_grad_losses"):
        assert set(summary[split_key].keys()) == {"compliant_prelift", "peg_in_hole"}
        for task in ("compliant_prelift", "peg_in_hole"):
            assert np.isfinite(summary[split_key][task]["total_loss"])

    # Objective diagnostics and normalization statistics
    diag = summary["objective_diagnostics"]
    for split_name in ("train", "val"):
        for task in ("compliant_prelift", "peg_in_hole"):
            pcts = diag[split_name][task]["percentage_of_total"]
            assert abs(sum(pcts.values()) - 100.0) < 1e-4

    norm_diag = summary["normalization_diagnostics"]
    assert norm_diag is not None
    prelift_state_sum = norm_diag["by_task"]["compliant_prelift"]["state_std_summary"]
    assert prelift_state_sum["num_channels"] == 23
    assert prelift_state_sum["num_at_floor"] >= 1
    assert 0 in prelift_state_sum["floor_channel_indices"]
    assert all(0.0 < w <= 10.0 for w in norm_diag["class_weights"])


def test_cli_accepts_initialize_from_and_rejects_resume_in_preflight(tmp_path: Path, capsys):
    arch = _make_tiny_arch()
    ckpt_path, parent_sha, _ = _make_synthetic_parent_ckpt(tmp_path, arch)
    train_sha = compute_split_sha256([f"tr_{i:03d}" for i in range(4)])
    trainer = _make_exp2_trainer(tmp_path, arch, parent_sha, train_sha)
    mock_bundle = _make_mock_verified_datasets(train_sha)

    with patch.object(train_hctt256, "HCTTExperimentTrainer", return_value=trainer):
        with patch.object(trainer, "load_verified_datasets", return_value=mock_bundle):
            rc = train_hctt256.main(
                [
                    "--config",
                    str(CAND_CFG_PATH),
                    "--device",
                    "cpu",
                    "--preflight-only",
                    "--initialize-from",
                    str(ckpt_path),
                ]
            )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["initialization_status"] == "parent_initialized"
    assert out["parent_checkpoint_sha256"] == parent_sha

    with patch.object(train_hctt256, "HCTTExperimentTrainer", return_value=trainer):
        with pytest.raises(ContractViolationError, match="--resume cannot be combined with --preflight-only"):
            train_hctt256.main(
                [
                    "--config",
                    str(CAND_CFG_PATH),
                    "--preflight-only",
                    "--resume",
                    str(ckpt_path),
                ]
            )


def test_v1_preflight_remains_compatible(tmp_path: Path):
    arch = _make_tiny_arch()
    train_sha = compute_split_sha256([f"tr_{i:03d}" for i in range(4)])
    v1_cfg = HCTTTrainingConfig(
        device="cpu",
        objective_version="v1",
        expected_train_split_sha256=train_sha,
        output_dir=str(tmp_path / "v1_runs"),
        checkpoint_dir=str(tmp_path / "v1_ckpts"),
    )
    trainer = HCTTExperimentTrainer(train_config=v1_cfg, arch_config=arch, repo_root=REPO_ROOT)
    mock_bundle = _make_mock_verified_datasets(train_sha)

    with patch.object(trainer, "load_verified_datasets", return_value=mock_bundle):
        summary = trainer.preflight_verify()

    assert summary["preflight_ok"] is True
    assert summary["objective_version"] == "v1"
    assert summary["is_random_init_smoke_test"] is True
    assert set(summary["train_no_grad_losses"].keys()) == {"compliant_prelift", "peg_in_hole"}
    assert set(summary["val_no_grad_losses"].keys()) == {"compliant_prelift", "peg_in_hole"}
    assert summary["normalization_diagnostics"] is None
