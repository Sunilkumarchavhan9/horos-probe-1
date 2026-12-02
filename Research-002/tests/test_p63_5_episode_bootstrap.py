"""Synthetic in-memory unit tests for P63.5 episode-level stratified cluster bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from world_model_vnext.contracts import ContractViolationError
from world_model_vnext.evaluator import HCTTReadOnlyEvaluator
from world_model_vnext.statistical_bootstrap import (
    EpisodeClassificationRecord,
    aggregate_confusion_matrices,
    compute_episode_confusion_matrix,
    compute_macro_f1_from_confusion_matrix,
    compute_per_class_f1_from_confusion_matrix,
    compute_percentile_confidence_bounds,
    evaluate_episode_stratified_bootstrap,
    group_episodes_from_arrays,
    resample_stratified_episode_indices,
    validate_strata,
)


def _make_five_mode_episodes() -> list[EpisodeClassificationRecord]:
    """Constructs synthetic in-memory episodes covering all 5 operational modes [0..4]."""
    return [
        EpisodeClassificationRecord(
            episode_id="ep_pih_01",
            stratum="peg_in_hole",
            y_true=np.array([0, 0, 1, 2, 2, 3, 4], dtype=np.int64),
            y_pred=np.array([0, 0, 1, 2, 3, 3, 4], dtype=np.int64),
        ),
        EpisodeClassificationRecord(
            episode_id="ep_pih_02",
            stratum="peg_in_hole",
            y_true=np.array([0, 1, 2, 3, 3, 4], dtype=np.int64),
            y_pred=np.array([0, 0, 2, 3, 3, 3], dtype=np.int64),
        ),
        EpisodeClassificationRecord(
            episode_id="ep_pre_01",
            stratum="compliant_prelift",
            y_true=np.array([0, 0, 2, 2, 3, 4], dtype=np.int64),
            y_pred=np.array([0, 0, 2, 2, 3, 4], dtype=np.int64),
        ),
        EpisodeClassificationRecord(
            episode_id="ep_pre_02",
            stratum="compliant_prelift",
            y_true=np.array([0, 1, 2, 3, 4], dtype=np.int64),
            y_pred=np.array([0, 1, 2, 2, 4], dtype=np.int64),
        ),
    ]


def test_hand_calculated_confusion_matrix_and_pooled_macro_f1() -> None:
    """Tests exact 5x5 confusion matrix, per-class F1, and pooled vs mean-episode F1."""
    ep1 = EpisodeClassificationRecord(
        episode_id="ep1",
        stratum="s1",
        y_true=np.array([0, 0, 1, 2], dtype=np.int64),
        y_pred=np.array([0, 1, 1, 2], dtype=np.int64),
    )
    ep2 = EpisodeClassificationRecord(
        episode_id="ep2",
        stratum="s1",
        y_true=np.array([3, 3, 4], dtype=np.int64),
        y_pred=np.array([3, 4, 4], dtype=np.int64),
    )
    cm = aggregate_confusion_matrices([ep1, ep2])
    expected_cm = np.array(
        [
            [1, 1, 0, 0, 0],  # mode 0: TP=1, FN=1
            [0, 1, 0, 0, 0],  # mode 1: TP=1, FP=1
            [0, 0, 1, 0, 0],  # mode 2: TP=1
            [0, 0, 0, 1, 1],  # mode 3: TP=1, FN=1
            [0, 0, 0, 0, 1],  # mode 4: TP=1, FP=1
        ],
        dtype=np.int64,
    )
    assert np.array_equal(cm, expected_cm)

    # Hand-calculated F1s: 0->2/3, 1->2/3, 2->1.0, 3->2/3, 4->2/3
    expected_macro = (2 / 3 + 2 / 3 + 1.0 + 2 / 3 + 2 / 3) / 5.0
    macro = compute_macro_f1_from_confusion_matrix(cm)
    assert macro == pytest.approx(expected_macro, abs=1e-12)

    # Mean episode-level F1 would average ep1=(2/3+2/3+1+0+0)/5=7/15 and ep2=(0+0+0+2/3+2/3)/5=4/15 -> 11/30
    ep1_macro = compute_macro_f1_from_confusion_matrix(ep1.confusion_matrix)
    ep2_macro = compute_macro_f1_from_confusion_matrix(ep2.confusion_matrix)
    assert 0.5 * (ep1_macro + ep2_macro) != pytest.approx(macro, abs=1e-3)


def test_repeated_episode_selection_contributes_multiple_times() -> None:
    """Proves repeated cluster selection adds multiple copies of that episode's CM."""
    records = _make_five_mode_episodes()
    cm_once = aggregate_confusion_matrices(records, indices=[0])
    cm_thrice = aggregate_confusion_matrices(records, indices=[0, 0, 0])
    assert np.array_equal(cm_thrice, 3 * cm_once)


def test_episode_level_vs_timestep_level_resampling() -> None:
    """Proves episode-cluster bootstrap reflects between-episode variance (unlike timestep)."""
    # 4 episodes in one stratum: 2 perfect (1.0), 2 all-wrong on mode 0/1 (0.0)
    # Within each episode all timesteps are identical, so episode-level CI is wide,
    # whereas each episode stays intact as a cluster.
    records = [
        EpisodeClassificationRecord("e1", "s", np.zeros(20, dtype=np.int64), np.zeros(20, dtype=np.int64)),
        EpisodeClassificationRecord("e2", "s", np.zeros(20, dtype=np.int64), np.zeros(20, dtype=np.int64)),
        EpisodeClassificationRecord("e3", "s", np.ones(20, dtype=np.int64), np.zeros(20, dtype=np.int64)),
        EpisodeClassificationRecord("e4", "s", np.ones(20, dtype=np.int64), np.zeros(20, dtype=np.int64)),
    ]
    res = evaluate_episode_stratified_bootstrap(records, n_bootstrap=500, seed=7, return_replicates=True)
    # In some replicates only e1,e2 or only e3,e4 are drawn -> macro_f1 hits 0.2 or 0.0!
    assert np.any(np.isclose(res["replicates"], 0.2))
    assert np.any(np.isclose(res["replicates"], 0.0))


def test_stratification_preservation() -> None:
    """Verifies each bootstrap replicate draws exact N_s episodes from each stratum s."""
    records = _make_five_mode_episodes()
    strata_map = validate_strata(records)
    rng = np.random.default_rng(123)
    for _ in range(50):
        idx = resample_stratified_episode_indices(strata_map, rng)
        assert len(idx) == len(records)
        drawn_strata = [records[i].stratum for i in idx]
        assert drawn_strata.count("peg_in_hole") == 2
        assert drawn_strata.count("compliant_prelift") == 2
        # Never mixes strata indices
        assert all(i in strata_map["peg_in_hole"] for i in idx[:2]) or all(
            i in strata_map["compliant_prelift"] for i in idx[:2]
        )


def test_reproducibility_and_seed_sensitivity() -> None:
    """Verifies identical output for same seed and distinct replicates for different seeds."""
    records = _make_five_mode_episodes()
    r1 = evaluate_episode_stratified_bootstrap(records, n_bootstrap=200, seed=99, return_replicates=True)
    r2 = evaluate_episode_stratified_bootstrap(records, n_bootstrap=200, seed=99, return_replicates=True)
    r3 = evaluate_episode_stratified_bootstrap(records, n_bootstrap=200, seed=100, return_replicates=True)

    assert np.array_equal(r1["replicates"], r2["replicates"])
    assert r1["lcb95"] == r2["lcb95"]
    assert not np.array_equal(r1["replicates"], r3["replicates"])


def test_rare_mode_representation_and_replicate_with_absent_class() -> None:
    """Checks episodes_with_class tracking and replicates where a rare class is absent."""
    records = [
        EpisodeClassificationRecord("e1", "s", np.array([0, 1, 2, 3], dtype=np.int64), np.array([0, 1, 2, 3], dtype=np.int64)),
        EpisodeClassificationRecord("e2", "s", np.array([0, 1, 2, 3], dtype=np.int64), np.array([0, 1, 2, 3], dtype=np.int64)),
        EpisodeClassificationRecord("e3", "s", np.array([0, 1, 2, 3], dtype=np.int64), np.array([0, 1, 2, 3], dtype=np.int64)),
        EpisodeClassificationRecord("e_rare", "s", np.array([4, 4], dtype=np.int64), np.array([4, 4], dtype=np.int64)),
    ]
    res = evaluate_episode_stratified_bootstrap(records, n_bootstrap=200, seed=42, return_replicates=True)
    assert res["point_estimate"] == pytest.approx(1.0)
    assert res["episodes_with_class"][4] == 1
    assert res["per_class"]["Impact"]["episodes_with_class"] == 1
    # Whenever e_rare is not drawn, mode 4 is absent -> F1_4 = 0.0 -> macro_f1_all_5 = 0.8
    assert np.any(np.isclose(res["replicates"], 0.8))


def test_class_absent_from_original_sample_disclosed() -> None:
    """Verifies zero-support class in original sample scores 0.0 and is explicitly disclosed."""
    records = [
        EpisodeClassificationRecord("e1", "s1", np.array([0, 1, 2, 3], dtype=np.int64), np.array([0, 1, 2, 3], dtype=np.int64)),
        EpisodeClassificationRecord("e2", "s1", np.array([0, 1, 2, 3], dtype=np.int64), np.array([0, 1, 2, 3], dtype=np.int64)),
    ]
    res = evaluate_episode_stratified_bootstrap(records, n_bootstrap=100, seed=5)
    assert res["zero_support_classes_in_sample"] == [4]
    assert "4" in res["absent_class_disclosure"]
    assert res["per_class"]["Impact"]["support"] == 0
    assert res["per_class"]["Impact"]["f1"] == 0.0
    assert res["point_estimate"] == pytest.approx(0.8)
    assert res["lcb95"] == pytest.approx(0.8)


def test_single_episode_edge_case() -> None:
    """Verifies single-episode input produces deterministic zero-variance bounds."""
    records = [
        EpisodeClassificationRecord(
            "only_ep",
            "solo",
            np.array([0, 1, 2, 3, 4], dtype=np.int64),
            np.array([0, 1, 2, 3, 4], dtype=np.int64),
        )
    ]
    res = evaluate_episode_stratified_bootstrap(records, n_bootstrap=100, seed=1)
    assert res["n_episodes"] == 1
    assert res["n_strata"] == 1
    assert res["point_estimate"] == 1.0
    assert res["lcb95"] == 1.0
    assert res["bootstrap_std"] == 0.0


def test_percentile_lcb95_ordering_and_interpolation() -> None:
    """Verifies exact linear percentile interpolation and bound ordering."""
    replicates = np.linspace(0.5, 0.9, 21)
    bounds = compute_percentile_confidence_bounds(replicates)
    assert bounds["lcb95"] == pytest.approx(float(np.percentile(replicates, 5.0, method="linear")), abs=1e-6)
    assert 0.0 <= bounds["ci95_lower"] <= bounds["lcb95"] <= bounds["bootstrap_median"] <= bounds["ci95_upper"] <= 1.0


@pytest.mark.parametrize(
    "y_true,y_pred",
    [
        (np.array([0, 5], dtype=np.int64), np.array([0, 1], dtype=np.int64)),
        (np.array([0, 1], dtype=np.int64), np.array([-1, 1], dtype=np.int64)),
        (np.array([0.0, 1.0]), np.array([0, 1], dtype=np.int64)),
        (np.array([True, False]), np.array([0, 1], dtype=np.int64)),
    ],
)
def test_invalid_labels_rejected(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    with pytest.raises(ContractViolationError):
        EpisodeClassificationRecord("bad_lbl", "s1", y_true, y_pred)


def test_misaligned_lengths_and_empty_inputs_rejected() -> None:
    with pytest.raises(ContractViolationError):
        EpisodeClassificationRecord("misaligned", "s1", np.array([0, 1], dtype=np.int64), np.array([0], dtype=np.int64))

    with pytest.raises(ContractViolationError):
        EpisodeClassificationRecord("empty_arr", "s1", np.array([], dtype=np.int64), np.array([], dtype=np.int64))

    with pytest.raises(ContractViolationError):
        evaluate_episode_stratified_bootstrap([])

    with pytest.raises(ContractViolationError):
        group_episodes_from_arrays(["e1", "e1"], ["s1"], [0, 1], [0, 1])


def test_invalid_strata_and_inconsistent_episode_strata_rejected() -> None:
    with pytest.raises(ContractViolationError):
        EpisodeClassificationRecord("ep", "   ", np.array([0], dtype=np.int64), np.array([0], dtype=np.int64))

    with pytest.raises(ContractViolationError):
        group_episodes_from_arrays(["e1", "e1"], ["s1", "s2"], [0, 1], [0, 1])

    with pytest.raises(ContractViolationError):
        evaluate_episode_stratified_bootstrap(_make_five_mode_episodes(), n_bootstrap=0)


def test_evaluator_static_wrapper_accepts_records_and_flat_arrays() -> None:
    """Verifies HCTTReadOnlyEvaluator.evaluate_mode_bootstrap works for both input shapes."""
    records = _make_five_mode_episodes()
    res_rec = HCTTReadOnlyEvaluator.evaluate_mode_bootstrap(records=records, n_bootstrap=100, seed=11)

    ep_ids = [r.episode_id for r in records for _ in range(len(r.y_true))]
    strata = [r.stratum for r in records for _ in range(len(r.y_true))]
    yt = np.concatenate([r.y_true for r in records])
    yp = np.concatenate([r.y_pred for r in records])
    res_flat = HCTTReadOnlyEvaluator.evaluate_mode_bootstrap(
        episode_ids=ep_ids, strata=strata, y_true=yt, y_pred=yp, n_bootstrap=100, seed=11
    )

    assert res_rec == res_flat
    assert res_rec["n_episodes"] == 4
    assert res_rec["n_strata"] == 2
