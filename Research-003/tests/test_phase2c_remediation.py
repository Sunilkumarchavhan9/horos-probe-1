"""Phase 2C focused tests: velocity contract, residual prediction, horizon loss, early stopping & E1-E5 configs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

if importlib.util.find_spec("torch") is None:
    pytest.skip("torch not installed in this environment (use .venv-torch).", allow_module_level=True)

import torch

from probe1_world_model.predictive_dataset_pipeline import (
    EarlyStoppingTracker,
    apply_prediction_mode,
    build_dataset_manifest,
    classify_dataset_eligibility,
    compute_const_vel_prior,
    gaussian_nll_loss,
    validate_velocity_contract,
    weighted_gaussian_nll_loss,
)
from probe1_world_model.unified_hctt_bridge import predict_constant_velocity_baseline

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_EPISODES = [
    REPO_ROOT / "Research-003/experiments/phase043_modal_smoke_22_artifacts/phase043-modal-smoke-22/episodes/ep_pilot_0000_telemetry.json",
    REPO_ROOT / "Research-003/experiments/phase043_modal_smoke_24_artifacts/phase043-modal-smoke-24/episodes/ep_pilot_0000_telemetry.json",
    REPO_ROOT / "Research-003/experiments/phase043_modal_smoke_26_artifacts/phase043-modal-smoke-26/episodes/ep_pilot_0000_telemetry.json",
    REPO_ROOT / "Research-003/experiments/phase23u_verified_ep00/p16_nominal_approach_00.json",
    REPO_ROOT / "Research-003/experiments/phase23z_verified_ep01/p16_nominal_approach_01.json",
]
E_CONFIGS = [
    REPO_ROOT / "Research-003/configs/phase2c_e1_direct_baseline_inactive.json",
    REPO_ROOT / "Research-003/configs/phase2c_e2_residual_const_vel_inactive.json",
    REPO_ROOT / "Research-003/configs/phase2c_e3_residual_early_stop_inactive.json",
    REPO_ROOT / "Research-003/configs/phase2c_e4_residual_horizon_weighted_inactive.json",
    REPO_ROOT / "Research-003/configs/phase2c_e5_residual_regularized_inactive.json",
]


def test_velocity_contract_rejects_mixed_sources_units_and_bad_dt() -> None:
    native = {"episode_id": "ep_n", "dq_source": "native_simulator", "dq_unit": "rad/s", "dt_min_s": 0.01}
    derived = {"episode_id": "ep_d", "dq_source": "finite_difference_derived", "dq_unit": "rad/s", "dt_min_s": 0.01}

    assert validate_velocity_contract([native], require_native_dq=True)["valid"] is True
    with pytest.raises(ValueError, match="Mixed velocity sources"):
        validate_velocity_contract([native, derived], allow_mixed_sources=False)
    with pytest.raises(ValueError, match="requires native_simulator"):
        validate_velocity_contract([derived], require_native_dq=True)
    with pytest.raises(ValueError, match="dq_unit mismatch"):
        validate_velocity_contract([{**native, "dq_unit": "deg/s"}])
    with pytest.raises(ValueError, match="missing or unknown dq_source"):
        validate_velocity_contract([{**native, "dq_source": None}])
    with pytest.raises(ValueError, match="non-positive timestamp interval"):
        validate_velocity_contract([{**native, "dt_min_s": 0.0}])


def test_zero_residual_equals_exact_constant_velocity_and_is_causal() -> None:
    hist = torch.randn(4, 10, 14)
    zeros = torch.zeros(4, 20, 14)
    res_pred = apply_prediction_mode(zeros, hist, prediction_mode="residual_const_vel", dt_s=0.01)
    cv_ref = predict_constant_velocity_baseline(hist, dt_s=0.01, future_horizon=20)
    assert torch.allclose(res_pred, cv_ref, atol=1e-6)

    # Direct mode preserves raw output unchanged
    raw = torch.randn(4, 20, 14)
    assert torch.equal(apply_prediction_mode(raw, hist, prediction_mode="direct", dt_s=0.01), raw)

    # Prior depends strictly on anchor state hist[:, -1, :]
    hist_mod = hist.clone()
    hist_mod[:, :-1, :] += 100.0
    assert torch.equal(compute_const_vel_prior(hist, 0.01, 20), compute_const_vel_prior(hist_mod, 0.01, 20))

    with pytest.raises(ValueError, match="Unsupported prediction_mode"):
        apply_prediction_mode(raw, hist, prediction_mode="invalid_mode")


def test_weighted_gaussian_nll_and_validation() -> None:
    pm = torch.randn(4, 20, 14)
    plv = torch.zeros(4, 20, 14)
    tg = torch.randn(4, 20, 14)
    unw = gaussian_nll_loss(pm, plv, tg)
    uni = weighted_gaussian_nll_loss(pm, plv, tg, horizon_weights=[1.0] * 20)
    assert torch.allclose(unw, uni, atol=1e-6)

    with pytest.raises(ValueError, match="horizon_weights length"):
        weighted_gaussian_nll_loss(pm, plv, tg, horizon_weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="strictly positive"):
        weighted_gaussian_nll_loss(pm, plv, tg, horizon_weights=[0.0] + [1.0] * 19)


def test_early_stopping_tracker_logic() -> None:
    tr = EarlyStoppingTracker(patience=2, min_delta=0.01)
    assert tr.update(1, 1.00) is True
    assert tr.update(2, 0.995) is False  # improvement < min_delta
    assert tr.should_stop is False
    assert tr.update(3, float("nan")) is False  # non-finite counted as bad epoch
    assert tr.should_stop is True
    assert tr.best_epoch == 1
    assert tr.best_value == pytest.approx(1.00)


def test_real_dataset_eligibility_and_near_duplicates() -> None:
    if not all(p.is_file() for p in REAL_EPISODES):
        pytest.skip("Real episode artifacts absent.")
    records, manifest = build_dataset_manifest(REAL_EPISODES)
    audit = classify_dataset_eligibility(records, manifest["episodes"], near_duplicate_q_rmse_threshold=0.05)
    assert audit["independent_episode_count"] == 5
    assert audit["sources_present"] == ["finite_difference_derived", "native_simulator"]
    # smoke_22 vs smoke_26 should be flagged as near-duplicate (q_rmse ~0.0358 < 0.05)
    assert any(
        "smoke-22" in p["episode_a"] and "smoke-26" in p["episode_b"]
        for p in audit["near_duplicates"]
    )
    by_id = {e["episode_id"]: e for e in audit["per_episode"]}
    assert by_id["p16_nominal_approach_00"]["eligibility"] == "ELIGIBLE_NATIVE_DQ_NO_FRICTION"
    assert by_id["p16_nominal_approach_01"]["eligibility"] == "ELIGIBLE_NATIVE_DQ_NO_FRICTION"
    assert by_id["phase043-modal-smoke-22_ep_pilot_0000"]["eligibility"] == "ELIGIBLE_KINEMATICS_ONLY_DERIVED_DQ"


def test_e1_to_e5_configs_all_inactive_and_isolated() -> None:
    for path in E_CONFIGS:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        assert cfg["training_permitted"] == 0
        assert cfg["offline_training_authorized"] == 0
        assert cfg["persistence_enabled"] == 0
        assert cfg["execution_authorized"] == 0
        assert cfg["held_out_test_episode"] == "p16_nominal_approach_01"
