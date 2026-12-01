"""P63.0 software-only benchmark readiness & evaluation contract verification tests.

Uses small synthetic in-memory fixtures with known expected outputs.
Does not train models, modify weights, or make scientific performance claims.
"""

import hashlib
import json
import math

import numpy as np
import pytest
import torch

from world_model_vnext import (
    BENCHMARK_ACCEPTANCE_TARGETS,
    COMPROMISED_HOLDOUT_ID,
    CompromisedHoldoutError,
    ContractViolationError,
    EXECUTION_AUTHORIZED,
    HCTTNConfig,
    HCTTNWorldModel,
    MultiRateTemporalAdapter,
    TRAINING_PERMITTED,
    get_compromised_sample_ids,
    is_compromised_holdout_path,
    is_compromised_holdout_sample_id,
)
from world_model_vnext.evaluator import (
    _compute_auroc,
    _compute_calibration_metrics,
    _compute_multiclass_f1,
    _compute_r2,
)


EXPECTED_12_HEAD_SHAPES = lambda b, h_fut, n_max, s_dim: {
    "delta_state": (b, h_fut, s_dim),
    "net_wrench": (b, h_fut, 6),
    "contact_forces": (b, h_fut, n_max, 3),
    "contact_mode_probs": (b, h_fut, n_max, 5),
    "time_to_slip": (b, n_max),
    "contact_loss_prob": (b, n_max),
    "dynamic_mass": (b, 2),
    "friction_estimates": (b, n_max, 2),
    "compliance_estimates": (b, n_max),
    "stability_margin": (b, 1),
    "recovery_feasibility": (b, 4),
    "trust_score": (b, 1),
}


def _make_synthetic_hcttn_inputs(batch: int = 2, t_hist: int = 10, h_fut: int = 20, n_contacts: int = 4, n_max: int = 5):
    torch.manual_seed(6300 + n_contacts)
    cfg = HCTTNConfig(history_horizon=t_hist, max_future_horizon=h_fut, max_contacts=n_max)
    hist_states = torch.randn(batch, t_hist, cfg.state_dim)
    hist_actions = torch.randn(batch, t_hist, cfg.action_dim)
    hist_contact_tokens = torch.randn(batch, t_hist, n_max, cfg.contact_token_dim)
    contact_mask = torch.zeros(batch, n_max, dtype=torch.bool)
    contact_mask[:, :n_contacts] = True
    hist_contact_tokens[:, :, n_contacts:, :] = 0.0
    future_actions = torch.randn(batch, h_fut, cfg.action_dim)
    return cfg, hist_states, hist_actions, hist_contact_tokens, contact_mask, future_actions


@pytest.mark.parametrize("n_contacts", [3, 4, 5])
def test_p63_01_variable_contact_topologies_and_12_head_schema(n_contacts: int):
    """Verifies N in {3, 4, 5} support and exact 12-head output schema & masking."""
    cfg, hist_s, hist_a, hist_ct, mask, fut_a = _make_synthetic_hcttn_inputs(n_contacts=n_contacts)
    model = HCTTNWorldModel(cfg)
    model.eval()
    with torch.no_grad():
        out = model(hist_s, hist_a, hist_ct, mask, fut_a)

    expected = EXPECTED_12_HEAD_SHAPES(2, 20, 5, cfg.state_dim)
    assert set(out.keys()) == set(expected.keys())
    assert len(out) == 12
    for key, shape in expected.items():
        assert tuple(out[key].shape) == shape
        assert torch.all(torch.isfinite(out[key]))

    if n_contacts < 5:
        assert torch.allclose(out["contact_forces"][:, :, n_contacts:, :], torch.zeros(1))
        assert torch.allclose(out["friction_estimates"][:, n_contacts:, :], torch.zeros(1))
        assert torch.allclose(out["compliance_estimates"][:, n_contacts:], torch.zeros(1))


@pytest.mark.parametrize("n_contacts", [3, 4, 5])
def test_p63_02_contact_permutation_invariance_and_equivariance(n_contacts: int):
    """Verifies global head invariance (< 1e-5) and per-contact equivariance (< 1e-5)."""
    cfg, hist_s, hist_a, hist_ct, mask, fut_a = _make_synthetic_hcttn_inputs(batch=1, n_contacts=n_contacts)
    model = HCTTNWorldModel(cfg)
    model.eval()

    perm = torch.tensor(list(reversed(range(n_contacts))) + list(range(n_contacts, 5)), dtype=torch.long)
    hist_ct_perm = hist_ct[:, :, perm, :]
    mask_perm = mask[:, perm]

    with torch.no_grad():
        out_orig = model(hist_s, hist_a, hist_ct, mask, fut_a)
        out_perm = model(hist_s, hist_a, hist_ct_perm, mask_perm, fut_a)

    invariant_keys = ("delta_state", "net_wrench", "dynamic_mass", "stability_margin", "recovery_feasibility", "trust_score")
    for k in invariant_keys:
        err = float(torch.max(torch.abs(out_orig[k] - out_perm[k])).item())
        assert err < 1e-5, f"{k} invariance error {err} >= 1e-5"

    equivariant_keys_time = ("contact_forces", "contact_mode_probs")
    for k in equivariant_keys_time:
        err = float(torch.max(torch.abs(out_orig[k][:, :, perm] - out_perm[k])).item())
        assert err < 1e-5, f"{k} equivariance error {err} >= 1e-5"

    equivariant_keys_static = ("time_to_slip", "contact_loss_prob", "friction_estimates", "compliance_estimates")
    for k in equivariant_keys_static:
        err = float(torch.max(torch.abs(out_orig[k][:, perm] - out_perm[k])).item())
        assert err < 1e-5, f"{k} equivariance error {err} >= 1e-5"


def test_p63_03_transient_impact_peak_preservation_over_1ms():
    """Verifies >1 ms impact spike at 1000 Hz is 100% preserved at 100 Hz."""
    adapter = MultiRateTemporalAdapter(physics_rate_hz=1000, controller_rate_hz=200, model_rate_hz=100)
    T_1khz = 100  # 100 ms -> 10 steps at 100 Hz
    forces = np.full((T_1khz, 4, 3), 1.0, dtype=np.float32)
    slip_vels = np.zeros((T_1khz, 4, 2), dtype=np.float32)
    states = np.zeros((T_1khz, 23), dtype=np.float32)

    # Inject a 2 ms (> 1 ms) impact spike inside window [30:40] on finger 1 normal force (idx 0)
    forces[34:36, 1, 0] = 48.5
    slip_vels[35, 1, 0] = 0.02

    res = adapter.downsample_1khz_to_100hz(forces, slip_vels, states)
    # 100 Hz bin 3 covers 1 kHz steps [30:40]
    assert float(res["peak_normal_forces_100hz"][3, 1]) == pytest.approx(48.5, abs=1e-5)
    assert bool(res["slip_onset_flags_100hz"][3, 1]) is True


def test_p63_04_causal_future_window_and_anti_privileged_enforcement():
    """Verifies zero anti-causal leakage across future steps and privileged metadata rejection."""
    cfg, hist_s, hist_a, hist_ct, mask, fut_a = _make_synthetic_hcttn_inputs(batch=1, n_contacts=4)
    model = HCTTNWorldModel(cfg)
    model.eval()

    fut_a_perturbed = fut_a.clone()
    fut_a_perturbed[:, 5:, :] += 50.0  # Perturb actions strictly after horizon k=4 (0-indexed)

    with torch.no_grad():
        out_a = model(hist_s, hist_a, hist_ct, mask, fut_a)
        out_b = model(hist_s, hist_a, hist_ct, mask, fut_a_perturbed)

    # Horizons 0..4 (1..5 steps) must be bitwise identical
    assert torch.equal(out_a["delta_state"][:, :5, :], out_b["delta_state"][:, :5, :])
    assert torch.equal(out_a["net_wrench"][:, :5, :], out_b["net_wrench"][:, :5, :])

    with pytest.raises(ContractViolationError):
        model(hist_s, hist_a, hist_ct, mask, fut_a, metadata={"mu_true": 0.42})


def test_p63_05_multi_horizon_mse_and_sysid_r2_calculations():
    """Verifies episode-level multi-horizon MSE reduction and segment-conditioned R^2."""
    # 3 episodes, 20 future steps, state_dim=2
    rng = np.random.default_rng(6305)
    y_true = rng.normal(0.0, 1.0, size=(3, 20, 2))
    pred_b3 = y_true + 0.5
    pred_hctt = y_true + 0.2  # MSE ratio = 0.04 / 0.25 = 0.16 -> 84% reduction

    horizons = (1, 3, 5, 10, 20)
    reductions = {}
    for h in horizons:
        mse_b3_ep = np.mean((y_true[:, :h, :] - pred_b3[:, :h, :]) ** 2, axis=(1, 2))
        mse_hctt_ep = np.mean((y_true[:, :h, :] - pred_hctt[:, :h, :]) ** 2, axis=(1, 2))
        mse_b3 = float(np.mean(mse_b3_ep))
        mse_hctt = float(np.mean(mse_hctt_ep))
        reductions[h] = (mse_b3 - mse_hctt) / mse_b3
        assert reductions[h] == pytest.approx(0.84, abs=1e-6)
        assert reductions[h] >= BENCHMARK_ACCEPTANCE_TARGETS["multi_horizon_mse_reduction_min"]

    # System-ID R^2: dynamic segments (|a| > 0.05) vs constant target (unidentifiable -> None)
    m_true = np.array([0.30, 0.45, 0.60, 0.75], dtype=np.float64)
    m_pred = np.array([0.31, 0.44, 0.59, 0.74], dtype=np.float64)
    r2_dyn = _compute_r2(m_true, m_pred)
    assert r2_dyn is not None and r2_dyn > 0.99
    assert _compute_r2(np.array([0.35, 0.35, 0.35]), np.array([0.35, 0.35, 0.35])) is None


def test_p63_06_ood_calibration_and_conformal_metrics():
    """Verifies OOD AUROC, 5-mode Macro-F1, ECE/Brier, and split-conformal coverage."""
    # Perfect OOD separation
    scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    assert _compute_auroc(scores, labels) == pytest.approx(1.0, abs=1e-6)

    # 5-class Macro-F1
    y_true = np.array([0, 1, 2, 3, 4, 0, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 2, 3, 4, 0, 2], dtype=np.int64)
    f1_res = _compute_multiclass_f1(y_true, y_pred)
    assert f1_res["macro_f1_all_5"] == pytest.approx(1.0, abs=1e-6)

    # Calibration ECE / Brier
    probs = np.eye(5, dtype=np.float64)[y_true]
    cal = _compute_calibration_metrics(probs, y_true)
    assert cal["ece"] == pytest.approx(0.0, abs=1e-6)
    assert cal["brier_score"] == pytest.approx(0.0, abs=1e-6)

    # Split-conformal finite-sample quantile rank (alpha=0.10, n=60 -> rank 55 <= 60)
    n_calib = 60
    alpha = 0.10
    rank = math.ceil((n_calib + 1) * (1.0 - alpha))
    assert rank == 55
    calib_scores = np.linspace(0.01, 0.60, n_calib)
    q_hat = float(np.sort(calib_scores)[rank - 1])
    test_scores = np.linspace(0.01, 0.60, 100)
    coverage = float(np.mean(test_scores <= q_hat))
    assert coverage >= BENCHMARK_ACCEPTANCE_TARGETS["conformal_coverage_min"]


def test_p63_07_deterministic_benchmark_manifest_and_quarantine_guard():
    """Verifies deterministic manifest hashing and Stage 3.5 holdout quarantine rejection."""
    episodes = [
        {"episode_id": "ep_002", "seed": 2002, "stratum": "OOD_LowMu"},
        {"episode_id": "ep_001", "seed": 2001, "stratum": "ID_Nominal"},
    ]

    def build_manifest(items):
        canonical = sorted(items, key=lambda x: x["episode_id"])
        payload = {"benchmark": "P63.0", "episodes": canonical}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        payload["manifest_sha256"] = digest
        return payload

    m1 = build_manifest(episodes)
    m2 = build_manifest(list(reversed(episodes)))
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert m1["episodes"][0]["episode_id"] == "ep_001"

    assert is_compromised_holdout_path(f"experiments/stage35_production/{COMPROMISED_HOLDOUT_ID}_archive.npz") is True
    sample_id = sorted(get_compromised_sample_ids())[0]
    assert is_compromised_holdout_sample_id(sample_id) is True
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0
