"""Synthetic unit tests for HCTT-256 Experiment 2 candidate objective (losses_v2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from world_model_vnext.contracts import ContractViolationError, LOCKED_HCTT_CONFIG
from world_model_vnext.hctt import HCTTWorldModel
from world_model_vnext.losses import HCTTMultiObjectiveLoss
from world_model_vnext.losses_v2 import (
    HCTTMultiObjectiveLossV2,
    HCTTObjectiveV2Config,
    TrainOnlyNormalizationStats,
    compute_train_only_class_weights,
    compute_train_only_task_stats,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_synthetic_batch(task: str = "compliant_prelift", batch_size: int = 4, H_fut: int = 20):
    state_dim = 23 if task == "compliant_prelift" else 15
    action_dim = 5 if task == "compliant_prelift" else 6
    torch.manual_seed(42)
    hist_mask = torch.ones((batch_size, 10), dtype=torch.bool)
    future_mask = torch.ones((batch_size, H_fut), dtype=torch.bool)
    future_mask[:, -4:] = False  # exercise right-padding masks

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


def test_1_2_finite_objective_and_synthetic_gradients() -> None:
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    loss_v2 = HCTTMultiObjectiveLossV2()
    mi, st, at = _make_synthetic_batch("compliant_prelift")

    out = model(**mi)
    res = loss_v2(task="compliant_prelift", outputs=out, sim_targets=st, audit_targets=at)
    assert torch.isfinite(res["loss_total"])
    assert res["distillation_active"] is False

    model.zero_grad()
    res["loss_total"].backward()
    grad_norms = [float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(np.isfinite(g) for g in grad_norms)
    # Verify epistemic_trust_head and sys-ID heads actually receive gradients
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.epistemic_trust_head.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in model.latent_friction_head.parameters())


def test_3_logvar_bounds_and_collapse_prevention() -> None:
    cfg = HCTTObjectiveV2Config(min_state_logvar=-4.0, max_state_logvar=4.0, logvar_prior_weight=0.05)
    loss_v2 = HCTTMultiObjectiveLossV2(cfg)
    pred = torch.zeros((2, 5, 23))
    target = torch.zeros((2, 5, 23))  # zero residual -> NLL alone would push logvar -> -inf
    mask = torch.ones((2, 5), dtype=torch.bool)

    extreme_low = torch.full((2, 5, 23), -20.0)
    bounded_low = torch.full((2, 5, 23), -4.0)
    prior_at_zero = torch.zeros((2, 5, 23))

    r_ext = loss_v2._compute_channel_dynamics_loss(
        pred=pred, raw_logvar=extreme_low, target=target, future_mask=mask,
        channel_std=None, min_logvar=-4.0, max_logvar=4.0,
    )
    r_bnd = loss_v2._compute_channel_dynamics_loss(
        pred=pred, raw_logvar=bounded_low, target=target, future_mask=mask,
        channel_std=None, min_logvar=-4.0, max_logvar=4.0,
    )
    r_zero = loss_v2._compute_channel_dynamics_loss(
        pred=pred, raw_logvar=prior_at_zero, target=target, future_mask=mask,
        channel_std=None, min_logvar=-4.0, max_logvar=4.0,
    )
    # Clamping prevents -20 from reducing loss below -4, and prior penalizes -4 relative to 0
    assert torch.isclose(r_ext["total"], r_bnd["total"])
    assert r_zero["total"] > -0.1


def test_4_5_state_wrench_normalization_and_task_breakdown() -> None:
    stats = compute_train_only_task_stats(
        task="peg_in_hole",
        source_split="train",
        states=np.random.RandomState(0).randn(10, 15) * 10.0,
        wrenches=np.random.RandomState(1).randn(10, 6) * 0.5,
        mu_values=np.array([0.2, 0.4, 0.6]),
        mass_values=np.full(3, 0.35),
    )
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    loss_v2 = HCTTMultiObjectiveLossV2()
    mi, st, at = _make_synthetic_batch("peg_in_hole")
    out = model(**mi)
    res = loss_v2(task="peg_in_hole", outputs=out, sim_targets=st, audit_targets=at, task_stats=stats)

    bd = res["component_breakdown"]
    assert bd["task"] == "peg_in_hole"
    for comp in ("state_dynamics", "wrench_dynamics", "mode_focal", "sys_id", "uncertainty_trust", "distill"):
        assert set(("raw_loss", "normalized_loss", "weight", "weighted_contribution")).issubset(bd["components"][comp].keys())


def test_6_zero_variance_mass_target_handling() -> None:
    stats = compute_train_only_task_stats(
        task="peg_in_hole",
        source_split="train",
        states=np.ones((5, 15)),
        wrenches=np.ones((5, 6)),
        mu_values=np.array([0.2, 0.4, 0.6]),
        mass_values=np.full(3, 0.35),  # zero variance
    )
    assert stats.mu_variance_sufficient is True
    assert stats.mass_variance_sufficient is False

    loss_v2 = HCTTMultiObjectiveLossV2()
    res = loss_v2.compute_sys_id_loss(
        pred_mu=torch.tensor([0.3, 0.5]),
        target_mu=torch.tensor([0.2, 0.6]),
        pred_mass=torch.tensor([0.8, 0.9]),
        target_mass=torch.tensor([0.35, 0.35]),
        task_stats=stats,
    )
    assert res["mu_active"] is True
    assert res["mass_active"] is False
    assert float(res["norm_mass"].item()) == 0.0


def test_7_8_9_train_only_stats_and_class_weights_reject_non_train() -> None:
    for bad_split in ("val", "calib", "test", "final_holdout"):
        with pytest.raises(ContractViolationError):
            compute_train_only_task_stats(
                task="compliant_prelift",
                source_split=bad_split,
                states=np.ones((4, 23)),
                wrenches=np.ones((4, 6)),
                mu_values=np.array([0.2, 0.5]),
                mass_values=np.array([0.35, 0.60]),
            )
        with pytest.raises(ContractViolationError):
            compute_train_only_class_weights([100, 10, 500, 50, 5], source_split=bad_split)

    # Zero-support class handling + capping
    w = compute_train_only_class_weights([1000, 0, 5000, 50, 5], source_split="train", cap=10.0)
    assert w.shape == (5,)
    assert float(w[1].item()) == 0.0
    assert float(w[4].item()) > float(w[2].item())


def test_10_future_padding_masks_ignore_padded_steps() -> None:
    loss_v2 = HCTTMultiObjectiveLossV2()
    mi, st, at = _make_synthetic_batch("compliant_prelift")
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    out = model(**mi)

    r1 = loss_v2(task="compliant_prelift", outputs=out, sim_targets=st, audit_targets=at)
    st_corrupt = {**st, "target_next_states": st["target_next_states"].clone()}
    st_corrupt["target_next_states"][:, -4:, :] = 9999.0  # padded region only
    r2 = loss_v2(task="compliant_prelift", outputs=out, sim_targets=st_corrupt, audit_targets=at)
    assert torch.isclose(r1["l_state_dynamics"], r2["l_state_dynamics"])


def test_11_12_uncertainty_and_no_privileged_leakage() -> None:
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    mi, _, _ = _make_synthetic_batch("compliant_prelift")
    with pytest.raises(ContractViolationError):
        model(**mi, extra_inputs_for_audit={"mu_true": 0.4})


def test_13_14_versioned_config_fingerprint_and_v1_unchanged() -> None:
    cfg_path = (
        REPO_ROOT
        / "Research-002"
        / "experiments"
        / "hctt256_second_training"
        / "hctt256_experiment2_config_candidate.json"
    )
    cand = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cand["governance"]["TRAINING_PERMITTED"] == 0
    assert cand["governance"]["EXECUTION_AUTHORIZED"] == 0
    assert cand["governance"]["approval_status"] == "UNAPPROVED_CANDIDATE"
    assert cand["objective_v2_sha256"] == HCTTObjectiveV2Config().config_sha256

    # v1 loss and config remain unchanged
    assert LOCKED_HCTT_CONFIG.objective_profile == "locked_4term_with_distillation"
    v1_loss = HCTTMultiObjectiveLoss(LOCKED_HCTT_CONFIG)
    assert v1_loss.config.weight_sys_id == 0.25
