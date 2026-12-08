"""Synthetic unit tests for HCTT-256 Experiment 2 v2.1 objective, gradients, sampler, and trainer integration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from world_model_vnext.contracts import ContractViolationError, LOCKED_HCTT_CONFIG
from world_model_vnext.hctt import HCTTWorldModel
from world_model_vnext.losses import HCTTMultiObjectiveLoss
from world_model_vnext.losses_v2 import (
    HCTTMultiObjectiveLossV2,
    HCTTObjectiveV2Config,
    compute_train_only_class_weights,
    compute_train_only_task_stats,
)
from world_model_vnext.runner import TrainingAuthorizationError
from world_model_vnext.trainer import (
    HCTTExperimentTrainer,
    HCTTTrainingConfig,
    build_task_balanced_batches,
    compute_split_sha256,
    compute_train_only_normalization_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_batch(task: str = "compliant_prelift", batch_size: int = 4, H_fut: int = 20):
    state_dim = 23 if task == "compliant_prelift" else 15
    action_dim = 5 if task == "compliant_prelift" else 6
    torch.manual_seed(42)
    hist_mask = torch.ones((batch_size, 10), dtype=torch.bool)
    future_mask = torch.ones((batch_size, H_fut), dtype=torch.bool)
    future_mask[:, -4:] = False

    model_inputs = {
        "task": task,
        "hist_states": torch.randn(batch_size, 10, state_dim),
        "hist_prev_actions": torch.randn(batch_size, 10, action_dim),
        "hist_wrenches": torch.randn(batch_size, 10, 6),
        "hist_mask": hist_mask,
        "future_actions": torch.randn(batch_size, H_fut, action_dim),
        "future_action_mask": future_mask,
    }
    sim_targets = {
        "target_next_states": torch.randn(batch_size, H_fut, state_dim),
        "target_next_wrenches": torch.randn(batch_size, H_fut, 6),
        "future_mask": future_mask,
    }
    target_modes = torch.randint(0, 5, (batch_size, H_fut))
    target_modes[~future_mask] = -100
    audit_targets = {
        "target_modes": target_modes,
        "target_mu": torch.tensor([0.2, 0.4, 0.5, 0.6], dtype=torch.float32)[:batch_size],
        "target_mass": torch.tensor([0.35, 0.45, 0.55, 0.70], dtype=torch.float32)[:batch_size],
        "teacher_representations": None,
    }
    return model_inputs, sim_targets, audit_targets


def _make_mock_train_ds_and_audit():
    rng = np.random.RandomState(123)
    episodes = []
    targets = {}
    train_sids = []
    for idx in range(6):
        task = "compliant_prelift" if idx < 3 else "peg_in_hole"
        s_dim = 23 if task == "compliant_prelift" else 15
        a_dim = 5 if task == "compliant_prelift" else 6
        T = 20 if task == "compliant_prelift" else 30
        sid = f"syn_train_{idx:03d}"
        train_sids.append(sid)
        ep = SimpleNamespace(
            sample_id=sid,
            task=task,
            states=rng.randn(T, s_dim).astype(np.float32),
            actions=rng.randn(T, a_dim).astype(np.float32),
            next_states=rng.randn(T, s_dim).astype(np.float32),
            wrenches=rng.randn(T, 6).astype(np.float32),
            next_wrenches=rng.randn(T, 6).astype(np.float32),
            episode_length=T,
        )
        episodes.append(ep)
        mass_val = 0.35 + 0.1 * idx if task == "compliant_prelift" else 0.35
        targets[sid] = SimpleNamespace(
            modes=rng.randint(0, 5, size=(T,), dtype=np.int64),
            step_mu_true=np.full((T,), 0.2 + 0.1 * idx, dtype=np.float32),
            step_mass_kg=np.full((T,), mass_val, dtype=np.float32),
        )

    def iter_homogeneous_batches(batch_size: int = 2, task: str = "compliant_prelift", shuffle: bool = False, seed: int = 0):
        matched = [e for e in episodes if e.task == task]
        if shuffle:
            r = np.random.RandomState(seed)
            r.shuffle(matched)
        # Repeat/split into distinct batch counts (prelift=3, pih=5 via 1-ep chunks) to test unequal lengths
        batches = []
        step = 1 if task == "peg_in_hole" else 2
        for start in range(0, len(matched), step):
            e = matched[start]
            batches.append({"task": task, "sample_ids": [e.sample_id]})
        if task == "peg_in_hole":
            batches = batches + batches[:2]  # 5 batches vs 2 batches for prelift
        return batches

    mock_ds = SimpleNamespace(episodes=episodes, iter_homogeneous_batches=iter_homogeneous_batches)
    mock_audit = SimpleNamespace(targets_by_sample_id=targets)
    train_sha = compute_split_sha256(train_sids)
    return mock_ds, mock_audit, train_sha, train_sids


# ---------------------------------------------------------------------------
# Workstreams A, B, C, D: Raw Logvar, Recovery Gradients, Prior, Unit Invariance
# ---------------------------------------------------------------------------


def test_1_2_3_raw_logvar_recovery_gradients_and_v1_compatibility() -> None:
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    mi, st, at = _make_synthetic_batch("compliant_prelift")
    out = model(**mi)
    assert "raw_state_logvar" in out and "raw_wrench_logvar" in out
    assert torch.allclose(out["pred_state_logvar"], torch.clamp(out["raw_state_logvar"], min=-10.0, max=6.0))
    assert torch.allclose(out["pred_wrench_logvar"], torch.clamp(out["raw_wrench_logvar"], min=-10.0, max=6.0))

    loss_v2 = HCTTMultiObjectiveLossV2()
    mask = torch.ones((2, 4), dtype=torch.bool)
    pred = torch.zeros((2, 4, 6))
    target = torch.zeros((2, 4, 6))

    # Below lower bound (-10 < -4), inside (0), above upper bound (+8 > +4)
    for raw_val, expected_sign in ((-10.0, -1.0), (8.0, 1.0)):
        raw_lv = torch.full((2, 4, 6), raw_val, requires_grad=True)
        dyn = loss_v2._compute_channel_dynamics_loss(
            pred=pred, raw_logvar=raw_lv, target=target, future_mask=mask, channel_std=None
        )
        assert torch.isfinite(dyn["total"])
        dyn["total"].backward()
        assert raw_lv.grad is not None and torch.isfinite(raw_lv.grad).all()
        mean_grad = float(raw_lv.grad.mean().item())
        assert abs(mean_grad) > 1e-3
        assert np.sign(mean_grad) == expected_sign

    # Full synthetic model backward pass yields nonzero grads on logvar & trust heads
    model.zero_grad()
    res = loss_v2(task="compliant_prelift", outputs=out, sim_targets=st, audit_targets=at)
    res["loss_total"].backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.kinematics_logvar_head["compliant_prelift"].parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.epistemic_trust_head.parameters())


def test_4_analytical_prior_optimum_zero_and_unit_residual() -> None:
    cfg = HCTTObjectiveV2Config(
        nll_weight=0.50,
        logvar_prior_weight=0.05,
        logvar_prior_mean=0.0,
        mse_weight=0.0,
        logvar_oob_penalty_weight=0.0,
    )
    loss_v2 = HCTTMultiObjectiveLossV2(cfg)
    mask = torch.ones((1, 1), dtype=torch.bool)
    pred = torch.zeros((1, 1, 1))

    # Zero residual: optimum is v* = 0.0 - 0.50 / (4 * 0.05) = -2.5
    v_opt_zero = torch.tensor([[[-2.5]]], requires_grad=True)
    dyn_zero = loss_v2._compute_channel_dynamics_loss(
        pred=pred, raw_logvar=v_opt_zero, target=torch.zeros((1, 1, 1)), future_mask=mask, channel_std=None
    )
    dyn_zero["total"].backward()
    assert abs(float(v_opt_zero.grad.item())) < 1e-6

    # Unit standardized residual (e^2 = 1): optimum is v* = 0.0
    v_opt_unit = torch.tensor([[[0.0]]], requires_grad=True)
    dyn_unit = loss_v2._compute_channel_dynamics_loss(
        pred=pred, raw_logvar=v_opt_unit, target=torch.ones((1, 1, 1)), future_mask=mask, channel_std=None
    )
    dyn_unit["total"].backward()
    assert abs(float(v_opt_unit.grad.item())) < 1e-6


def test_5_6_7_nll_unit_invariance_and_normalized_likelihoods() -> None:
    loss_v2 = HCTTMultiObjectiveLossV2()
    mask = torch.ones((2, 3), dtype=torch.bool)
    pred = torch.tensor([[[1.0, 2.0]] * 3, [[0.5, -1.0]] * 3], dtype=torch.float32)
    target = torch.zeros_like(pred)
    std = torch.tensor([2.0, 0.5], dtype=torch.float32)
    raw_lv = torch.tensor([[[0.5, -0.5]] * 3, [[0.2, 0.1]] * 3], dtype=torch.float32)

    r1 = loss_v2._compute_channel_dynamics_loss(
        pred=pred, raw_logvar=raw_lv, target=target, future_mask=mask, channel_std=std
    )
    # Rescale physical units by c = 5.0: pred, target, std *= 5; raw_lv += 2*log(5)
    c = 5.0
    r2 = loss_v2._compute_channel_dynamics_loss(
        pred=pred * c,
        raw_logvar=raw_lv + 2.0 * float(np.log(c)),
        target=target * c,
        future_mask=mask,
        channel_std=std * c,
    )
    assert torch.isclose(r1["normalized"], r2["normalized"], atol=1e-5)


def test_8_9_10_separate_uncertainty_and_reliability_breakdown() -> None:
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    loss_v2 = HCTTMultiObjectiveLossV2()
    mi, st, at = _make_synthetic_batch("compliant_prelift")
    out = model(**mi)
    res = loss_v2(task="compliant_prelift", outputs=out, sim_targets=st, audit_targets=at)

    comps = res["component_breakdown"]["components"]
    for key in (
        "state_dynamics",
        "wrench_dynamics",
        "mode_focal",
        "sys_id_friction",
        "sys_id_mass",
        "state_uncertainty",
        "wrench_uncertainty",
        "prediction_reliability",
        "distill",
    ):
        assert key in comps
        assert np.isfinite(comps[key]["weighted_contribution"])
    assert comps["distill"]["active"] is False
    assert comps["distill"]["raw_loss"] == 0.0


# ---------------------------------------------------------------------------
# Workstreams E, F, G, I: Task-Balanced Sampler, Provenance, Caps, Trainer
# ---------------------------------------------------------------------------


def test_11_12_13_task_balanced_sampler_reproducibility_and_isolation() -> None:
    mock_ds, _, _, _ = _make_mock_train_ds_and_audit()
    b1, sum1 = build_task_balanced_batches(mock_ds, batch_size=2, seed=77, strategy="oversample_smaller", val_sample_ids=["val_001"])
    b2, sum2 = build_task_balanced_batches(mock_ds, batch_size=2, seed=77, strategy="oversample_smaller", val_sample_ids=["val_001"])

    assert sum1.steps_per_task["compliant_prelift"] == sum1.steps_per_task["peg_in_hole"]
    assert sum1.task_update_ratio == pytest.approx(1.0)
    assert sum1.oversampled_task == "compliant_prelift"
    assert [x["sample_ids"] for x in b1] == [x["sample_ids"] for x in b2]

    with pytest.raises(ContractViolationError, match="Validation sample_ids leaked"):
        build_task_balanced_batches(mock_ds, batch_size=2, seed=77, val_sample_ids=["syn_train_000"])


def test_14_15_16_17_train_only_provenance_and_validation_rejections() -> None:
    mock_ds, mock_audit, train_sha, train_sids = _make_mock_train_ds_and_audit()
    cfg = HCTTObjectiveV2Config()
    stats, cw = compute_train_only_normalization_bundle(
        train_ds=mock_ds,
        audit_loader=mock_audit,
        expected_train_split_sha256=train_sha,
        objective_cfg=cfg,
    )
    assert stats.train_split_sha256 == train_sha
    assert stats.by_task["compliant_prelift"].mass_variance_sufficient is True
    assert stats.by_task["peg_in_hole"].mass_variance_sufficient is False
    assert len(stats.stats_sha256) == 64

    with pytest.raises(ContractViolationError, match="split SHA-256"):
        compute_train_only_normalization_bundle(
            train_ds=mock_ds,
            audit_loader=mock_audit,
            expected_train_split_sha256="bad_sha",
            objective_cfg=cfg,
        )

    for bad_split in ("val", "calib", "test"):
        with pytest.raises(ContractViolationError):
            compute_train_only_task_stats(
                task="compliant_prelift",
                source_split=bad_split,
                train_split_sha256=train_sha,
                sample_ids=train_sids,
                states=np.ones((4, 23)),
                wrenches=np.ones((4, 6)),
                mu_values=np.array([0.2, 0.5]),
                mass_values=np.array([0.35, 0.55]),
            )

    with pytest.raises(ContractViolationError, match="Non-finite"):
        compute_train_only_task_stats(
            task="compliant_prelift",
            source_split="train",
            train_split_sha256=train_sha,
            sample_ids=train_sids,
            states=np.array([[np.nan] * 23]),
            wrenches=np.ones((1, 6)),
            mu_values=np.array([0.2]),
            mass_values=np.array([0.35]),
        )


def test_18_19_class_weight_cap_strictly_enforced() -> None:
    for counts in (
        [10000, 1, 5000, 50, 2],
        [1000, 0, 5000, 50, 5],
        [100, 100, 100, 100, 100],
        [1, 1000000, 1, 1, 1],
    ):
        w = compute_train_only_class_weights(counts, source_split="train", cap=10.0)
        assert float(w.max().item()) <= 10.0 + 1e-6
        for idx, c in enumerate(counts):
            if c == 0:
                assert float(w[idx].item()) == 0.0


def test_20_21_22_23_24_padding_v1_compat_and_trainer_v2_auth_disabled(tmp_path: Path) -> None:
    # Padding mask invariance
    loss_v2 = HCTTMultiObjectiveLossV2()
    mi, st, at = _make_synthetic_batch("compliant_prelift")
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    out = model(**mi)
    r1 = loss_v2(task="compliant_prelift", outputs=out, sim_targets=st, audit_targets=at)
    st_pad = {**st, "target_next_states": st["target_next_states"].clone()}
    st_pad["target_next_states"][:, -4:, :] = 9999.0
    r2 = loss_v2(task="compliant_prelift", outputs=out, sim_targets=st_pad, audit_targets=at)
    assert torch.isclose(r1["l_state_dynamics"], r2["l_state_dynamics"])

    # Candidate config remains unapproved & hashes match
    cand_path = (
        REPO_ROOT
        / "Research-002"
        / "experiments"
        / "hctt256_second_training"
        / "hctt256_experiment2_config_candidate.json"
    )
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    assert cand["governance"]["TRAINING_PERMITTED"] == 0
    assert cand["governance"]["EXECUTION_AUTHORIZED"] == 0
    assert cand["governance"]["approval_status"] == "UNAPPROVED_CANDIDATE"
    assert cand["objective_v2_sha256"] == HCTTObjectiveV2Config().config_sha256

    # v2 trainer integration with mock stats fails closed on training & preserves v1 config_sha256
    assert LOCKED_HCTT_CONFIG.objective_profile == "locked_4term_with_distillation"
    v1_trainer = HCTTExperimentTrainer(repo_root=REPO_ROOT)
    assert v1_trainer.config_sha256 == "7dcf97249f3ffeaa9855588e9148e14162a6a5d0a7fdaa53debf3770f1f5e11f"

    v2_cfg = HCTTTrainingConfig(
        experiment_id="hctt256_stage3_exp2_objective_v2_1",
        objective_version="v2",
        task_sampling_strategy="oversample_smaller",
        objective_v2_config=cand["objective_v2"],
        output_dir=str(tmp_path / "runs_v2"),
        checkpoint_dir=str(tmp_path / "ckpts_v2"),
    )
    v2_trainer = HCTTExperimentTrainer(train_config=v2_cfg, repo_root=REPO_ROOT)
    with pytest.raises(TrainingAuthorizationError):
        v2_trainer.train()

    mock_ds, mock_audit, train_sha, _ = _make_mock_train_ds_and_audit()
    v2_cfg_mock = HCTTTrainingConfig(
        experiment_id="hctt256_stage3_exp2_objective_v2_1",
        objective_version="v2",
        task_sampling_strategy="oversample_smaller",
        objective_v2_config=cand["objective_v2"],
        output_dir=str(tmp_path / "runs_v2_mock"),
        checkpoint_dir=str(tmp_path / "ckpts_v2_mock"),
        expected_train_split_sha256=train_sha,
    )
    v2_trainer_mock = HCTTExperimentTrainer(train_config=v2_cfg_mock, repo_root=REPO_ROOT)
    v2_trainer_mock.prepare_v2_statistics(train_ds=mock_ds, audit_loader=mock_audit)
    ckpt = v2_trainer_mock.save_checkpoint(
        tmp_path / "v2_ckpt.pt",
        epoch=0,
        fingerprints={"train_split_sha256": train_sha, "val_split_sha256": v2_cfg_mock.expected_val_split_sha256},
        val_loss=1.0,
    )
    loaded = v2_trainer_mock.load_checkpoint(ckpt)
    assert loaded["objective_version"] == "v2"
    assert loaded["objective_sha256"] == cand["objective_v2_sha256"]
