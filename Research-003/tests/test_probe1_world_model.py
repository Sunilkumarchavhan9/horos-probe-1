"""Unit tests for HOROS PROBE-1 v0.0.1 action-conditioned world-model package.

Uses SYNTHETIC fixtures strictly for software/contract verification (not Smoke evidence).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from probe1_3d.franka_peginhole_controller import FRANKA_HOME_Q_RAD
from probe1_world_model.baselines_and_eval import (
    build_predictor,
    estimate_ensemble_uncertainty,
    evaluate_multi_horizon,
    run_counterfactual_action_suite,
)
from probe1_world_model.dataset_adapter import (
    CanonicalEpisode,
    build_causal_windows,
    qualify_episode,
)
from probe1_world_model.predict import main as predict_main


def _synthetic_episode(num_steps: int = 60, episode_id: str = "ep_synth") -> CanonicalEpisode:
    q0 = FRANKA_HOME_Q_RAD.astype(np.float64)
    t = np.arange(num_steps, dtype=np.float64) * 0.01
    q = q0[None, :] + np.linspace(0.0, 0.04, num_steps)[:, None] * np.array([1.0, -0.5, 0.3, 0.2, 0.0, 0.1, -0.2])
    dq = np.zeros_like(q)
    dq[1:] = (q[1:] - q[:-1]) / 0.01
    qt = q + 0.01
    tip = np.column_stack([np.full(num_steps, 0.5), np.linspace(-0.02, 0.01, num_steps), np.full(num_steps, 0.16)])
    tv = np.zeros_like(tip)
    tv[1:] = (tip[1:] - tip[:-1]) / 0.01
    hole = np.array([0.5, 0.0, 0.035])
    return CanonicalEpisode(
        episode_id=episode_id,
        config_id="synth_cfg",
        dt_s=0.01,
        timestamps_s=t,
        q_rad=q,
        dq_rad_s=dq,
        dq_is_estimated=True,
        q_target_rad=qt,
        peg_tip_pos_m=tip,
        peg_tip_vel_m_s=tv,
        hole_rel_pos_m=tip - hole[None, :],
        contact_force_n=None,
        availability={"q_rad": "AVAILABLE", "applied_joint_efforts_nm": "UNAVAILABLE"},
        source_hashes={"synthetic": "not_real_data"},
    )


def test_episode_qualification_and_causal_window_boundaries() -> None:
    ep = _synthetic_episode(60)
    rep = qualify_episode(ep)
    assert rep["passed"] is True
    assert rep["within_joint_limits"] is True

    wins = build_causal_windows(ep, history_len=10, horizon=20, stride=5)
    assert len(wins) > 0
    # First window at anchor=0 must left-pad history mask cleanly
    w0 = wins[0]
    assert w0.hist_mask.shape == (10,)
    assert bool(w0.hist_mask[-1]) is True
    assert bool(w0.hist_mask[0]) is False
    # No future timestamps allowed in history
    assert float(w0.hist_timestamps_s[-1]) <= float(ep.timestamps_s[w0.anchor_idx]) + 1e-12
    assert np.array_equal(w0.target_q_rad[0], ep.q_rad[w0.anchor_idx + 1])


def test_qualify_episode_rejects_non_finite() -> None:
    ep = _synthetic_episode(30)
    bad_q = ep.q_rad.copy()
    bad_q[5, 2] = float("nan")
    bad_ep = CanonicalEpisode(**{**ep.__dict__, "q_rad": bad_q})
    rep = qualify_episode(bad_ep)
    assert rep["passed"] is False
    assert any("non-finite" in e for e in rep["errors"])


def test_counterfactual_action_conditioning_passes_for_physics_and_fails_for_cv() -> None:
    ep = _synthetic_episode(40)
    w = build_causal_windows(ep, history_len=10, horizon=10, stride=5)[2]

    cv_res = run_counterfactual_action_suite(build_predictor("constant_velocity"), w.hist_q_rad, w.hist_dq_rad_s)
    assert cv_res["action_conditioned"] is False

    for model_name in ("diagonal_effective", "coupled_effective", "lagrangian_franka"):
        res = run_counterfactual_action_suite(build_predictor(model_name), w.hist_q_rad, w.hist_dq_rad_s)
        assert res["action_conditioned"] is True, f"{model_name}: {res}"
        assert res["j0_directional_ok"] is True


def test_multi_horizon_eval_shapes_and_uncertainty() -> None:
    ep = _synthetic_episode(50)
    wins = build_causal_windows(ep, history_len=10, horizon=20, stride=10)
    ev = evaluate_multi_horizon(build_predictor("diagonal_effective"), wins, horizons=(1, 3, 5, 10, 20))
    assert set(ev["horizons"].keys()) == {"1", "3", "5", "10", "20"}
    assert len(ev["horizons"]["20"]["per_joint_pos_rmse_rad"]) == 7

    unc = estimate_ensemble_uncertainty(wins[0].hist_q_rad, wins[0].hist_dq_rad_s, wins[0].future_q_target_rad)
    assert unc["calibrated"] is False
    assert np.asarray(unc["q_std_rad"]).shape == (20, 7)
    assert np.all(np.asarray(unc["q_std_rad"]) >= 0.0)


def test_predict_cli_end_to_end_and_deterministic_manifest(tmp_path: Path) -> None:
    ep = _synthetic_episode(50)
    w = build_causal_windows(ep, history_len=10, horizon=20, stride=5)[2]
    inp = tmp_path / "input.json"
    inp.write_text(
        json.dumps(
            {
                "hist_q_rad": w.hist_q_rad.tolist(),
                "hist_dq_rad_s": w.hist_dq_rad_s.tolist(),
                "future_q_target_rad": w.future_q_target_rad.tolist(),
                "eval_only_target_q_rad": w.target_q_rad.tolist(),
                "eval_only_target_peg_tip_pos_m": w.target_peg_tip_pos_m.tolist(),
            }
        ),
        encoding="utf-8",
    )
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    assert predict_main(["--model", "diagonal_effective", "--input", str(inp), "--horizon", "20", "--output-dir", str(out1)]) == 0
    assert predict_main(["--model", "diagonal_effective", "--input", str(inp), "--horizon", "20", "--output-dir", str(out2)]) == 0
    assert (out1 / "predicted_states.json").read_text() == (out2 / "predicted_states.json").read_text()
    manifest = json.loads((out1 / "inference_manifest.json").read_text())
    assert manifest["future_observations_accessed_by_model"] is False
    assert (out1 / "prediction_vs_observation.svg").is_file()
    metrics = json.loads((out1 / "evaluation_metrics.json").read_text())
    assert metrics["evaluation_available"] is True
    assert metrics["joint_pos_rmse_rad"] >= 0.0
