"""P63.1.1 regression tests for PR #60 CodeRabbit review fixes."""

import time

import numpy as np
import pytest
import torch

from world_model_vnext import (
    ContractViolationError,
    HCTTNConfig,
    HCTTNReadOnlyEvaluator,
    HCTTNWorldModel,
)
from world_model_vnext.evaluator import _compute_auroc


def _make_perfect_predictions_and_targets(batch: int = 4, h_fut: int = 20, active_counts=None):
    if active_counts is None:
        active_counts = [3, 4, 5, 4][:batch]
    n_max = 5
    state_dim = 23
    rng = np.random.default_rng(6311)

    contact_mask = np.zeros((batch, n_max), dtype=bool)
    for b_idx, n_act in enumerate(active_counts):
        contact_mask[b_idx, :n_act] = True

    delta_state = rng.normal(0.0, 1.0, size=(batch, h_fut, state_dim))
    net_wrench = rng.normal(0.0, 1.0, size=(batch, h_fut, 6))
    contact_forces = rng.normal(0.0, 1.0, size=(batch, h_fut, n_max, 3))

    b_idx, h_idx, n_idx = np.meshgrid(np.arange(batch), np.arange(h_fut), np.arange(n_max), indexing="ij")
    mode_labels = (b_idx + h_idx + n_idx) % 5
    contact_mode_probs = np.eye(5, dtype=np.float64)[mode_labels]

    time_to_slip = np.full((batch, n_max), 0.25, dtype=np.float64)
    contact_loss_target = (np.arange(batch * n_max).reshape(batch, n_max) % 2).astype(np.int64)
    contact_loss_prob = np.where(contact_loss_target == 1, 0.9, 0.1)

    mass_true = np.linspace(0.30, 0.70, batch)
    dynamic_mass = np.stack([mass_true, np.full(batch, 0.02)], axis=-1)

    mu_true = np.linspace(0.2, 0.9, batch * n_max).reshape(batch, n_max)
    friction_estimates = np.stack([mu_true, np.full((batch, n_max), 0.01)], axis=-1)

    comp_true = np.linspace(1.5, 4.5, batch * n_max).reshape(batch, n_max)
    stability_margin = np.full((batch, 1), 0.42, dtype=np.float64)

    rec_labels = np.arange(batch) % 4
    rec_probs = np.eye(4, dtype=np.float64)[rec_labels]

    fail_labels = np.array([0 if i % 2 == 0 else 1 for i in range(batch)], dtype=np.int64)
    trust_score = np.where(fail_labels == 0, 0.95, 0.05).reshape(batch, 1)

    preds = {
        "delta_state": delta_state.copy(),
        "net_wrench": net_wrench.copy(),
        "contact_forces": contact_forces.copy(),
        "contact_mode_probs": contact_mode_probs.copy(),
        "time_to_slip": time_to_slip.copy(),
        "contact_loss_prob": contact_loss_prob.copy(),
        "dynamic_mass": dynamic_mass.copy(),
        "friction_estimates": friction_estimates.copy(),
        "compliance_estimates": comp_true.copy(),
        "stability_margin": stability_margin.copy(),
        "recovery_feasibility": rec_probs.copy(),
        "trust_score": trust_score.copy(),
    }
    targets = {
        "delta_state": delta_state.copy(),
        "net_wrench": net_wrench.copy(),
        "contact_forces": contact_forces.copy(),
        "contact_mode_probs": mode_labels.copy(),
        "time_to_slip": time_to_slip.copy(),
        "time_to_slip_identifiable_mask": contact_mask.copy(),
        "contact_loss_prob": contact_loss_target.copy(),
        "dynamic_mass": mass_true.copy(),
        "dynamic_mass_qualified_mask": np.ones(batch, dtype=bool),
        "friction_estimates": mu_true.copy(),
        "friction_identifiable_mask": contact_mask.copy(),
        "compliance_estimates": comp_true.copy(),
        "compliance_identifiable_mask": contact_mask.copy(),
        "stability_margin": stability_margin.copy(),
        "recovery_feasibility": rec_labels.copy(),
        "trust_score_failure": fail_labels.copy(),
    }
    return preds, targets, contact_mask


class TestP6311PredictionShapeValidation:
    """Finding 1: Malformed delta_state and contact_forces ranks raise ContractViolationError."""

    @pytest.mark.parametrize("bad_shape", [(4,), (4, 20)])
    def test_malformed_delta_state_rank_raises_contract_violation(self, bad_shape):
        preds, targets, contact_mask = _make_perfect_predictions_and_targets(batch=4)
        preds["delta_state"] = np.zeros(bad_shape, dtype=np.float64)
        ev = HCTTNReadOnlyEvaluator()
        with pytest.raises(ContractViolationError, match="delta_state"):
            ev.evaluate_predictions(preds, targets, contact_mask)

    @pytest.mark.parametrize("bad_shape", [(4,), (4, 20), (4, 20, 5)])
    def test_malformed_contact_forces_rank_raises_contract_violation(self, bad_shape):
        preds, targets, contact_mask = _make_perfect_predictions_and_targets(batch=4)
        preds["contact_forces"] = np.zeros(bad_shape, dtype=np.float64)
        ev = HCTTNReadOnlyEvaluator()
        with pytest.raises(ContractViolationError, match="contact_forces"):
            ev.evaluate_predictions(preds, targets, contact_mask)


class TestP6311ReferenceVsFutureContactActivity:
    """Finding 2: Separate reference-time mask from future-step contact activity mask."""

    def test_three_active_contacts_one_breaks_halfway(self):
        preds, targets, contact_mask = _make_perfect_predictions_and_targets(
            batch=2, h_fut=20, active_counts=[3, 3]
        )
        # Contact 2 is active at reference time, then breaks at step 10 in both samples
        future_contact_mask = np.broadcast_to(contact_mask[:, None, :], (2, 20, 5)).copy()
        future_contact_mask[:, 10:, 2] = False

        # Corrupt future targets on the broken contact steps 10..19 -> must be excluded from future metrics
        targets["contact_forces"][:, 10:, 2, :] = 1e6
        targets["contact_mode_probs"][:, 10:, 2] = 4
        preds["contact_mode_probs"][:, 10:, 2] = np.eye(5)[0]

        ev = HCTTNReadOnlyEvaluator()
        report = ev.evaluate_predictions(
            preds,
            targets,
            contact_mask=contact_mask,
            future_contact_mask=future_contact_mask,
        )

        # Reference-time topology and static heads keep all 3 initially active contacts per sample (6 total)
        assert report["batch_summary"]["contact_topology_counts"] == {"N=3": 2}
        assert report["head_metrics"]["contact_loss_prob"]["sample_count"] == 6
        assert report["head_metrics"]["time_to_slip"]["sample_count"] == 6
        assert report["head_metrics"]["friction_estimates"]["sample_count"] == 6
        assert report["head_metrics"]["compliance_estimates"]["sample_count"] == 6

        # Future-step metrics exclude the 2 * 10 = 20 broken future contact-steps (120 - 20 = 100)
        assert report["head_metrics"]["contact_forces"]["sample_count"] == 100
        assert report["head_metrics"]["contact_forces"]["mse"] == 0.0
        assert report["head_metrics"]["contact_mode_probs"]["sample_count"] == 100
        assert report["head_metrics"]["contact_mode_probs"]["macro_f1_present_modes"] == 1.0


class TestP6311AurocScalability:
    """Finding 3: Tie-aware O(n log n) time, O(n) memory Mann-Whitney U AUROC."""

    def test_perfect_reverse_tied_and_imbalanced(self):
        # Perfect separation
        assert _compute_auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
        # Reverse separation
        assert _compute_auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == 0.0
        # All tied scores
        assert _compute_auroc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 0, 1, 1])) == 0.5
        # Partial ties: pos=[0.5, 0.8], neg=[0.5] -> (0.5 + 1.0) / 2 = 0.75
        assert _compute_auroc(np.array([0.5, 0.5, 0.8]), np.array([0, 1, 1])) == 0.75
        # Imbalanced labels (1 positive, 9 negatives, positive strictly highest)
        scores = np.arange(10, dtype=np.float64)
        labels = np.array([0] * 9 + [1], dtype=np.int64)
        assert _compute_auroc(scores, labels) == 1.0
        # Single class returns None
        assert _compute_auroc(np.array([0.1, 0.2]), np.array([0, 0])) is None

    def test_large_synthetic_60k_samples_no_quadratic_allocation(self):
        n = 60_000
        scores = np.linspace(0.0, 1.0, n, dtype=np.float64)
        labels = np.zeros(n, dtype=np.int64)
        labels[n // 2 :] = 1
        t0 = time.perf_counter()
        auc = _compute_auroc(scores, labels)
        elapsed = time.perf_counter() - t0
        assert auc == 1.0
        assert elapsed < 2.0


class TestP6311HistoryVsFutureMaskInterpretation:
    """Finding 4: 3D contact_mask in evaluate_model is always history, even when T_hist == H_fut."""

    def test_3d_history_mask_with_t_hist_equal_h_fut_and_explicit_future_mask(self):
        torch.manual_seed(6311)
        B, T_hist, H_fut, N_max = 2, 10, 10, 5
        cfg = HCTTNConfig(history_horizon=T_hist, max_future_horizon=H_fut, max_contacts=N_max)
        model = HCTTNWorldModel(cfg)

        # History mask: earlier steps have N=2 active, final history step (-1) has N=4 active
        hist_mask = torch.zeros((B, T_hist, N_max), dtype=torch.bool)
        hist_mask[:, :-1, :2] = True
        hist_mask[:, -1, :4] = True

        inputs = {
            "hist_states": torch.randn(B, T_hist, cfg.state_dim),
            "hist_actions": torch.randn(B, T_hist, cfg.action_dim),
            "hist_contact_tokens": torch.randn(B, T_hist, N_max, cfg.contact_token_dim),
            "contact_mask": hist_mask,
            "future_actions": torch.randn(B, H_fut, cfg.action_dim),
        }

        ev = HCTTNReadOnlyEvaluator(horizons=(1, 3, 5, 10))
        # Without future_contact_mask: uses last history slice (N=4) as reference-time mask
        rep_hist_only = ev.evaluate_model(model, inputs)
        assert rep_hist_only["batch_summary"]["contact_topology_counts"] == {"N=4": 2}

        # With explicit future_contact_mask where 1 contact breaks halfway (steps 5..9):
        fut_contact_mask = np.zeros((B, H_fut, N_max), dtype=bool)
        fut_contact_mask[:, :, :4] = True
        fut_contact_mask[:, 5:, 3] = False

        targets = {
            "contact_forces": np.zeros((B, H_fut, N_max, 3), dtype=np.float64),
            "contact_loss_prob": np.zeros((B, N_max), dtype=np.int64),
        }
        rep_with_future = ev.evaluate_model(
            model, inputs, targets=targets, future_contact_mask=fut_contact_mask
        )
        # Reference-time topology and contact_loss_prob still use N=4 from hist_mask[:, -1, :]
        assert rep_with_future["batch_summary"]["contact_topology_counts"] == {"N=4": 2}
        assert rep_with_future["head_metrics"]["contact_loss_prob"]["sample_count"] == 8
        # Future contact_forces uses future_contact_mask: 2 * (10*4 - 5) = 70
        assert rep_with_future["head_metrics"]["contact_forces"]["sample_count"] == 70

    def test_evaluate_predictions_rejects_3d_contact_mask(self):
        preds, targets, contact_mask = _make_perfect_predictions_and_targets(batch=2, h_fut=20)
        mask_3d = np.broadcast_to(contact_mask[:, None, :], (2, 20, 5)).copy()
        ev = HCTTNReadOnlyEvaluator()
        with pytest.raises(ContractViolationError, match="2D reference-time mask"):
            ev.evaluate_predictions(preds, targets, contact_mask=mask_3d)
