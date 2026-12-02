"""P63.1 unit and scientific-integrity tests for HCTTNReadOnlyEvaluator.

Uses deterministic synthetic in-memory fixtures only.
No model training, weight updates, or empirical claims from untrained weights.
"""

import numpy as np
import pytest
import torch

from world_model_vnext import (
    ContractViolationError,
    EXECUTION_AUTHORIZED,
    HCTTNConfig,
    HCTTNReadOnlyEvaluator,
    HCTTReadOnlyEvaluator,
    HCTTNWorldModel,
    TRAINING_PERMITTED,
    verify_redacted_benchmark_output,
)
from world_model_vnext.hctt_n_evaluator import (
    HCTTN_HEAD_NAMES,
    _assert_params_unchanged,
    _snapshot_model_params,
)


def _make_inputs(batch: int = 4, t_hist: int = 10, h_fut: int = 20, active_counts=None):
    torch.manual_seed(6310 + batch)
    n_max = 5
    cfg = HCTTNConfig(history_horizon=t_hist, max_future_horizon=h_fut, max_contacts=n_max)
    if active_counts is None:
        active_counts = [4] * batch
    contact_mask = torch.zeros(batch, n_max, dtype=torch.bool)
    hist_contact_tokens = torch.randn(batch, t_hist, n_max, cfg.contact_token_dim)
    for b_idx, n_act in enumerate(active_counts):
        contact_mask[b_idx, :n_act] = True
        hist_contact_tokens[b_idx, :, n_act:, :] = 0.0
    inputs = {
        "hist_states": torch.randn(batch, t_hist, cfg.state_dim),
        "hist_actions": torch.randn(batch, t_hist, cfg.action_dim),
        "hist_contact_tokens": hist_contact_tokens,
        "contact_mask": contact_mask,
        "future_actions": torch.randn(batch, h_fut, cfg.action_dim),
    }
    return cfg, inputs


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

    # Deterministic 5-class mode probs & labels across active contacts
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


@pytest.mark.parametrize("n_contacts", [3, 4, 5])
def test_p63_1_01_all_12_heads_and_n_3_4_5(n_contacts: int):
    cfg, inputs = _make_inputs(batch=2, active_counts=[n_contacts, n_contacts])
    model = HCTTNWorldModel(cfg)
    ev = HCTTNReadOnlyEvaluator()
    report = ev.evaluate_model(model, inputs)

    assert report["batch_summary"]["contact_topology_counts"] == {f"N={n_contacts}": 2}
    for h in HCTTN_HEAD_NAMES:
        assert h in report["head_metrics"]
        assert report["head_metrics"][h]["status"] == "NOT_AVAILABLE"
    assert report["head_metrics"]["inertia"]["status"] == "UNSUPPORTED"


def test_p63_1_02_mixed_contact_masks_and_dynamic_making_breaking():
    preds, targets, contact_mask = _make_perfect_predictions_and_targets(batch=3, active_counts=[3, 4, 5])
    ev = HCTTNReadOnlyEvaluator()
    report = ev.evaluate_predictions(preds, targets, contact_mask)

    assert report["batch_summary"]["contact_topology_counts"] == {"N=3": 1, "N=4": 1, "N=5": 1}
    assert report["head_metrics"]["contact_forces"]["sample_count"] == (3 + 4 + 5) * 20
    assert report["head_metrics"]["contact_forces"]["mse"] == 0.0

    # Dynamic 3D contact making/breaking mask (batch=3, H=20, N_max=5)
    mask_3d = np.broadcast_to(contact_mask[:, None, :], (3, 20, 5)).copy()
    mask_3d[0, 10:, 2] = False  # contact 2 breaks at step 10 in sample 0
    rep_dyn = ev.evaluate_predictions(preds, targets, contact_mask, future_contact_mask=mask_3d)
    assert rep_dyn["head_metrics"]["contact_forces"]["sample_count"] == (3 + 4 + 5) * 20 - 10
    assert rep_dyn["head_metrics"]["contact_loss_prob"]["sample_count"] == 3 + 4 + 5


def test_p63_1_03_inactive_contact_exclusion_and_future_padding():
    preds, targets, contact_mask = _make_perfect_predictions_and_targets(batch=2, active_counts=[3, 4])
    # Corrupt inactive contact slots with extreme values -> must be excluded from metrics
    targets["contact_forces"][0, :, 3:, :] = 1e6
    targets["time_to_slip"][0, 3:] = 1e6
    targets["friction_estimates"][0, 3:] = 1e6
    targets["compliance_estimates"][0, 3:] = 1e6
    targets["contact_mode_probs"][0, :, 3:] = 4
    preds["contact_mode_probs"][0, :, 3:] = np.eye(5)[0]

    # Corrupt padded future steps (steps 10..19) and mark them invalid
    fut_mask = np.ones((2, 20), dtype=bool)
    fut_mask[:, 10:] = False
    targets["delta_state"][:, 10:, :] = 1e6
    targets["net_wrench"][:, 10:, :] = 1e6
    targets["contact_forces"][:, 10:, :, :] = 1e6

    ev = HCTTNReadOnlyEvaluator()
    report = ev.evaluate_predictions(preds, targets, contact_mask, future_valid_mask=fut_mask)

    assert report["head_metrics"]["delta_state"]["horizons"]["H=10"]["mse"] == 0.0
    assert report["head_metrics"]["delta_state"]["horizons"]["H=20"]["mse"] == 0.0
    assert report["head_metrics"]["net_wrench"]["horizons"]["H=20"]["mse"] == 0.0
    assert report["head_metrics"]["contact_forces"]["mse"] == 0.0
    assert report["head_metrics"]["contact_forces"]["sample_count"] == (3 + 4) * 10
    assert report["head_metrics"]["contact_mode_probs"]["macro_f1_all_5"] == 1.0
    assert report["head_metrics"]["time_to_slip"]["mae"] == 0.0
    assert report["head_metrics"]["friction_estimates"]["r2"] == 1.0
    assert report["head_metrics"]["compliance_estimates"]["mae"] == 0.0


def test_p63_1_04_multihorizon_mode_and_sysid_metrics():
    preds, targets, contact_mask = _make_perfect_predictions_and_targets(batch=4, active_counts=[3, 4, 5, 4])
    # Known offset of +0.5 on delta_state -> MSE = 0.25, RMSE = 0.5 at every horizon
    preds["delta_state"] = targets["delta_state"] + 0.5
    ev = HCTTNReadOnlyEvaluator()
    report = ev.evaluate_predictions(preds, targets, contact_mask)

    for h in (1, 3, 5, 10, 20):
        hm = report["head_metrics"]["delta_state"]["horizons"][f"H={h}"]
        assert hm["status"] == "EVALUATED"
        assert hm["mse"] == pytest.approx(0.25, abs=1e-6)
        assert hm["rmse"] == pytest.approx(0.5, abs=1e-6)

    cm = report["head_metrics"]["contact_mode_probs"]
    assert cm["macro_f1_all_5"] == 1.0
    assert cm["ece"] == 0.0
    assert cm["brier_score"] == 0.0

    assert report["head_metrics"]["dynamic_mass"]["r2"] == 1.0
    assert report["head_metrics"]["friction_estimates"]["r2"] == 1.0
    assert report["head_metrics"]["compliance_estimates"]["r2"] == 1.0
    assert report["head_metrics"]["contact_loss_prob"]["auroc"] == 1.0
    assert report["head_metrics"]["recovery_feasibility"]["accuracy"] == 1.0
    assert report["head_metrics"]["trust_score"]["failure_auroc"] == 1.0


def test_p63_1_05_missing_and_unidentifiable_targets():
    preds, targets, contact_mask = _make_perfect_predictions_and_targets(batch=4)
    # Remove qualified mask for mass & set identifiable masks to False for compliance/time_to_slip
    del targets["dynamic_mass_qualified_mask"]
    targets["compliance_identifiable_mask"][:] = False
    targets["time_to_slip_identifiable_mask"][:] = False
    del targets["stability_margin"]

    ev = HCTTNReadOnlyEvaluator()
    report = ev.evaluate_predictions(preds, targets, contact_mask)

    assert report["head_metrics"]["dynamic_mass"]["status"] == "UNIDENTIFIABLE"
    assert report["head_metrics"]["dynamic_mass"]["r2"] is None
    assert report["head_metrics"]["compliance_estimates"]["status"] == "UNIDENTIFIABLE"
    assert report["head_metrics"]["time_to_slip"]["status"] == "UNIDENTIFIABLE"
    assert report["head_metrics"]["stability_margin"]["status"] == "NOT_AVAILABLE"
    assert report["head_metrics"]["inertia"]["status"] == "UNSUPPORTED"


def test_p63_1_06_privileged_input_and_nonfinite_prediction_rejection():
    cfg, inputs = _make_inputs(batch=2)
    model = HCTTNWorldModel(cfg)
    ev = HCTTNReadOnlyEvaluator()

    bad_inputs = dict(inputs)
    bad_inputs["mu_true"] = 0.5
    with pytest.raises(ContractViolationError):
        ev.evaluate_model(model, bad_inputs)

    bad_meta = dict(inputs)
    bad_meta["metadata"] = {"contact_modes": [1, 2, 3]}
    with pytest.raises(ContractViolationError):
        ev.evaluate_model(model, bad_meta)

    preds, targets, contact_mask = _make_perfect_predictions_and_targets(batch=2)
    preds["net_wrench"][0, 0, 0] = float("nan")
    with pytest.raises(ContractViolationError):
        ev.evaluate_predictions(preds, targets, contact_mask)


def test_p63_1_07_zero_parameter_mutation_and_deterministic_redacted_report():
    cfg, inputs = _make_inputs(batch=2, active_counts=[3, 5])
    model = HCTTNWorldModel(cfg)
    model.train()  # Confirm evaluate_model switches to eval() cleanly and restores state
    before = _snapshot_model_params(model)

    ev = HCTTNReadOnlyEvaluator()
    rep1 = ev.evaluate_model(model, inputs)
    rep2 = ev.evaluate_model(model, inputs)
    assert model.training is True
    _assert_params_unchanged(model, before)
    assert rep1 == rep2

    verify_redacted_benchmark_output(rep1)
    assert rep1["governance"]["TRAINING_PERMITTED"] == 0
    assert rep1["governance"]["EXECUTION_AUTHORIZED"] == 0
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0
    assert "FLAGGED_FOR_APPROVAL" in rep1["unresolved_decisions"]["contact_mode_macro_f1_gate"]
    assert "FLAGGED_FOR_APPROVAL" in rep1["unresolved_decisions"]["mass_acceleration_conditioning"]

    # Mutating a parameter directly must be caught by _assert_params_unchanged
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    with pytest.raises(ContractViolationError):
        _assert_params_unchanged(model, before)

    # Backward compatibility: HCTTReadOnlyEvaluator remains importable
    assert HCTTReadOnlyEvaluator is not None
