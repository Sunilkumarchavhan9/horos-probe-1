"""Synthetic statistical stress tests for P63.6 audit of episode-level bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from world_model_vnext.contracts import ContractViolationError
from world_model_vnext.statistical_bootstrap import (
    EpisodeClassificationRecord,
    compute_macro_f1_from_confusion_matrix,
    compute_percentile_confidence_bounds,
    evaluate_episode_stratified_bootstrap,
    validate_cluster_independence,
)


def test_stress_cluster_dependence_wider_ci_than_timestep_bootstrap() -> None:
    """Proves correlated episodes yield much wider CI under cluster bootstrap than timestep."""
    # 10 episodes, 50 timesteps each: 7 episodes always-correct, 3 episodes always-wrong on Mode 1.
    records = []
    for i in range(7):
        yt = np.tile(np.array([0, 1, 2, 3, 4], dtype=np.int64), 10)
        yp = yt.copy()
        records.append(EpisodeClassificationRecord(f"good_{i}", "s", yt, yp, source_cluster_id=f"seed_{i}"))
    for i in range(3):
        yt = np.tile(np.array([0, 1, 2, 3, 4], dtype=np.int64), 10)
        yp = np.where(yt == 1, 0, yt)
        records.append(EpisodeClassificationRecord(f"bad_{i}", "s", yt, yp, source_cluster_id=f"seed_{7 + i}"))

    ep_res = evaluate_episode_stratified_bootstrap(records, n_bootstrap=1000, seed=42, require_source_cluster_id=True)
    ep_width = ep_res["ci95_upper"] - ep_res["ci95_lower"]

    # Naive timestep-level bootstrap (invalid, breaks cluster correlation)
    yt_all = np.concatenate([r.y_true for r in records])
    yp_all = np.concatenate([r.y_pred for r in records])
    rng = np.random.default_rng(42)
    ts_f1s = []
    n_ts = len(yt_all)
    for _ in range(1000):
        idx = rng.integers(0, n_ts, size=n_ts)
        cm = np.bincount(yt_all[idx] * 5 + yp_all[idx], minlength=25).reshape(5, 5)
        ts_f1s.append(compute_macro_f1_from_confusion_matrix(cm))
    ts_width = float(np.percentile(ts_f1s, 97.5) - np.percentile(ts_f1s, 2.5))

    assert ep_res["independence_metadata_verified"] is True
    assert ep_res["n_unique_source_clusters"] == 10
    assert ep_width > 2.0 * ts_width


def test_stress_unequal_episode_lengths_aggregate_cm_weighting() -> None:
    """Longer episodes contribute proportionally more timesteps to aggregate CM."""
    short_ep = EpisodeClassificationRecord(
        "short",
        "s",
        np.array([0, 1, 2, 3, 4], dtype=np.int64),
        np.array([0, 1, 2, 3, 4], dtype=np.int64),
    )
    # 10x longer episode where mode 4 is always misclassified as mode 0
    long_yt = np.tile(np.array([0, 1, 2, 3, 4], dtype=np.int64), 10)
    long_yp = np.where(long_yt == 4, 0, long_yt)
    long_ep = EpisodeClassificationRecord("long", "s", long_yt, long_yp)

    res = evaluate_episode_stratified_bootstrap([short_ep, long_ep], n_bootstrap=200, seed=7)
    # Mode 4 has TP=1, FN=10 -> F1_4 = 2 / (2 + 10) = 1/6, NOT 0.5
    assert res["per_class"]["Impact"]["support"] == 11
    assert res["per_class"]["Impact"]["f1"] == pytest.approx(2.0 / 12.0, abs=1e-6)


def test_stress_severe_class_imbalance_and_rare_stratum_concentration() -> None:
    """Rare modes concentrated in one stratum are preserved by stratified resampling."""
    records = []
    # Stratum A (10 episodes): 95% Mode 0, 5% Mode 2/3, 0% Mode 1/4
    for i in range(10):
        yt = np.array([0] * 18 + [2, 3], dtype=np.int64)
        records.append(EpisodeClassificationRecord(f"a_{i}", "stratum_a", yt, yt.copy()))
    # Stratum B (2 episodes): holds all rare Mode 1 and Mode 4
    records.append(EpisodeClassificationRecord("b_0", "stratum_b", np.array([1, 4], dtype=np.int64), np.array([1, 4], dtype=np.int64)))
    records.append(EpisodeClassificationRecord("b_1", "stratum_b", np.array([1, 4], dtype=np.int64), np.array([1, 0], dtype=np.int64)))

    res = evaluate_episode_stratified_bootstrap(records, n_bootstrap=300, seed=13, return_replicates=True)
    assert res["n_strata"] == 2
    assert res["strata_episode_counts"] == {"stratum_a": 10, "stratum_b": 2}
    # Because stratum_b has 2 episodes, P(all draws miss b_0 AND b_1) = 0; P(miss b_0) = 0.25
    assert res["lcb95"] < res["point_estimate"]


def test_stress_one_episode_stratum_zero_within_stratum_variance() -> None:
    """A stratum with N_s=1 contributes zero resampling variance from that stratum."""
    records = [
        EpisodeClassificationRecord("solo", "s_one", np.array([0, 1, 2, 3, 4], dtype=np.int64), np.array([0, 1, 2, 3, 4], dtype=np.int64)),
    ]
    res = evaluate_episode_stratified_bootstrap(records, n_bootstrap=200, seed=1)
    assert res["bootstrap_std"] == 0.0
    assert res["lcb95"] == res["point_estimate"] == res["ci95_upper"]


def test_stress_empty_class_replicates_and_degenerate_distribution() -> None:
    """Verifies empty-class replicates score 0.0 for missing class and degenerate CI collapses."""
    # Empty-class replicate test
    recs_sparse = [
        EpisodeClassificationRecord("e0", "s", np.array([0, 1, 2, 3], dtype=np.int64), np.array([0, 1, 2, 3], dtype=np.int64)),
        EpisodeClassificationRecord("e1", "s", np.array([0, 1, 2, 3], dtype=np.int64), np.array([0, 1, 2, 3], dtype=np.int64)),
        EpisodeClassificationRecord("e2", "s", np.array([4], dtype=np.int64), np.array([4], dtype=np.int64)),
    ]
    res_sparse = evaluate_episode_stratified_bootstrap(recs_sparse, n_bootstrap=300, seed=21, return_replicates=True)
    assert np.any(np.isclose(res_sparse["replicates"], 0.8))

    # Degenerate distribution: 5 identical perfect episodes
    recs_deg = [
        EpisodeClassificationRecord(f"d_{i}", "s", np.array([0, 1, 2, 3, 4], dtype=np.int64), np.array([0, 1, 2, 3, 4], dtype=np.int64))
        for i in range(5)
    ]
    res_deg = evaluate_episode_stratified_bootstrap(recs_deg, n_bootstrap=200, seed=21)
    assert res_deg["ci95_lower"] == res_deg["lcb95"] == res_deg["bootstrap_median"] == res_deg["ci95_upper"] == 1.0
    assert res_deg["bootstrap_std"] == 0.0


def test_stress_deterministic_quantile_and_mc_variability() -> None:
    """Verifies exact linear quantile calculation and MC stability at B=10,000 vs B=200."""
    # Exact linear interpolation check on [0.0, 0.1, ..., 1.0] (11 values)
    arr = np.linspace(0.0, 1.0, 11)
    bounds = compute_percentile_confidence_bounds(arr, method="linear")
    # 5th percentile of 11 points: index 0.05 * 10 = 0.5 -> midpoint between 0.0 and 0.1 = 0.05
    assert bounds["lcb95"] == pytest.approx(0.05, abs=1e-6)

    # Monte Carlo variability across seeds should be smaller at B=10,000 than B=200
    rng = np.random.default_rng(0)
    records = []
    for i in range(20):
        yt = np.tile(np.array([0, 1, 2, 3, 4], dtype=np.int64), 4)
        yp = yt.copy()
        flip = rng.random(len(yt)) < 0.15
        yp[flip] = (yp[flip] + 1) % 5
        records.append(EpisodeClassificationRecord(f"ep_{i}", "s", yt, yp))

    lcb_200 = [evaluate_episode_stratified_bootstrap(records, n_bootstrap=200, seed=s)["lcb95"] for s in range(5)]
    lcb_10k = [evaluate_episode_stratified_bootstrap(records, n_bootstrap=10000, seed=s)["lcb95"] for s in range(5)]
    assert np.std(lcb_10k) < np.std(lcb_200)


def test_stress_invalid_or_missing_independence_metadata_and_negative_seed() -> None:
    """Tests independence metadata enforcement, generator input, and negative seed rejection."""
    ep_no_meta = EpisodeClassificationRecord("e1", "s", np.array([0, 1], dtype=np.int64), np.array([0, 1], dtype=np.int64))
    with pytest.raises(ContractViolationError):
        evaluate_episode_stratified_bootstrap([ep_no_meta], n_bootstrap=10, require_source_cluster_id=True)

    ep_with_meta = EpisodeClassificationRecord(
        "e2", "s", np.array([0, 1], dtype=np.int64), np.array([0, 1], dtype=np.int64), source_cluster_id="seed_1"
    )
    # Partial metadata rejected
    with pytest.raises(ContractViolationError):
        validate_cluster_independence([ep_no_meta, ep_with_meta])

    # Shared source_cluster_id across two episode_ids rejected
    ep_dup_cluster = EpisodeClassificationRecord(
        "e3", "s", np.array([0, 1], dtype=np.int64), np.array([0, 1], dtype=np.int64), source_cluster_id="seed_1"
    )
    with pytest.raises(ContractViolationError):
        validate_cluster_independence([ep_with_meta, ep_dup_cluster])

    # Negative seed raises ContractViolationError (not ValueError)
    with pytest.raises(ContractViolationError):
        evaluate_episode_stratified_bootstrap([ep_with_meta], n_bootstrap=10, seed=-1)

    # Generator input works cleanly without silent exhaustion
    gen = (r for r in [ep_with_meta])
    res = evaluate_episode_stratified_bootstrap(gen, n_bootstrap=10, seed=0, require_source_cluster_id=True)  # type: ignore[arg-type]
    assert res["n_episodes"] == 1
    assert res["independence_metadata_verified"] is True
