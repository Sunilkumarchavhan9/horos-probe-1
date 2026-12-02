"""Synthetic in-memory integration tests for P63.7 evaluator integration & governance audit."""

from __future__ import annotations

import numpy as np
import pytest

from world_model_vnext.contracts import (
    BENCHMARK_ACCEPTANCE_TARGETS,
    ContractViolationError,
    OPERATIONAL_MODE_NAMES,
    SUPPORTED_OPERATIONAL_MODE_IDS,
)
from world_model_vnext.evaluator import HCTTReadOnlyEvaluator, _compute_multiclass_f1
from world_model_vnext.runner import (
    EXECUTION_AUTHORIZED,
    HCTTTrainingRunner,
    TRAINING_PERMITTED,
    TrainingAuthorizationError,
)
from world_model_vnext.statistical_bootstrap import (
    EpisodeClassificationRecord,
    OPERATIONAL_MODE_CLASS_IDS,
)


def _synthetic_records() -> list[EpisodeClassificationRecord]:
    return [
        EpisodeClassificationRecord(
            episode_id="syn_ep_0",
            stratum="peg_in_hole:nominal",
            y_true=np.array([0, 1, 2, 3, 4, 0, 2], dtype=np.int64),
            y_pred=np.array([0, 1, 2, 3, 4, 0, 3], dtype=np.int64),
            source_cluster_id="seed_100",
        ),
        EpisodeClassificationRecord(
            episode_id="syn_ep_1",
            stratum="peg_in_hole:nominal",
            y_true=np.array([0, 1, 2, 3, 4, 1], dtype=np.int64),
            y_pred=np.array([0, 0, 2, 3, 4, 1], dtype=np.int64),
            source_cluster_id="seed_101",
        ),
        EpisodeClassificationRecord(
            episode_id="syn_ep_2",
            stratum="compliant_prelift:nominal",
            y_true=np.array([0, 2, 2, 3, 4], dtype=np.int64),
            y_pred=np.array([0, 2, 2, 3, 4], dtype=np.int64),
            source_cluster_id="seed_102",
        ),
        EpisodeClassificationRecord(
            episode_id="syn_ep_3",
            stratum="compliant_prelift:nominal",
            y_true=np.array([0, 1, 2, 3, 4], dtype=np.int64),
            y_pred=np.array([0, 1, 2, 3, 3], dtype=np.int64),
            source_cluster_id="seed_103",
        ),
    ]


def test_evaluator_wrapper_integration_and_point_estimate_parity() -> None:
    """Verifies HCTTReadOnlyEvaluator.evaluate_mode_bootstrap matches _compute_multiclass_f1."""
    records = _synthetic_records()
    res = HCTTReadOnlyEvaluator.evaluate_mode_bootstrap(records=records, n_bootstrap=200, seed=42)

    yt_all = np.concatenate([r.y_true for r in records])
    yp_all = np.concatenate([r.y_pred for r in records])
    legacy = _compute_multiclass_f1(yt_all, yp_all)

    assert res["point_estimate"] == pytest.approx(legacy["macro_f1_all_5"], abs=1e-4)
    assert res["metric_name"] == "macro_f1_all_5"


def test_fixed_class_ordering_and_contract_consistency() -> None:
    """Verifies fixed class ordering [0, 1, 2, 3, 4] and confusion matrix alignment."""
    assert list(OPERATIONAL_MODE_CLASS_IDS) == [0, 1, 2, 3, 4]
    assert tuple(sorted(SUPPORTED_OPERATIONAL_MODE_IDS)) == OPERATIONAL_MODE_CLASS_IDS
    records = _synthetic_records()
    res = HCTTReadOnlyEvaluator.evaluate_mode_bootstrap(records=records, n_bootstrap=50, seed=1)
    assert res["class_ids"] == [0, 1, 2, 3, 4]
    assert list(res["per_class"].keys()) == [OPERATIONAL_MODE_NAMES[m] for m in range(5)]
    assert np.asarray(res["confusion_matrix"]).shape == (5, 5)


def test_source_cluster_validation_through_evaluator_wrapper() -> None:
    """Verifies source_cluster_id uniqueness and missing-metadata rejection via wrapper."""
    records = _synthetic_records()
    res = HCTTReadOnlyEvaluator.evaluate_mode_bootstrap(records=records, n_bootstrap=50, seed=1)
    assert res["independence_metadata_verified"] is True
    assert res["n_unique_source_clusters"] == 4

    dup = [
        EpisodeClassificationRecord("a", "s", np.array([0, 1], dtype=np.int64), np.array([0, 1], dtype=np.int64), "same"),
        EpisodeClassificationRecord("b", "s", np.array([0, 1], dtype=np.int64), np.array([0, 1], dtype=np.int64), "same"),
    ]
    with pytest.raises(ContractViolationError):
        HCTTReadOnlyEvaluator.evaluate_mode_bootstrap(records=dup, n_bootstrap=10, seed=1)


def test_reproducible_bootstrap_output_and_structured_completeness() -> None:
    """Verifies exact reproducibility and full required schema keys."""
    records = _synthetic_records()
    r1 = HCTTReadOnlyEvaluator.evaluate_mode_bootstrap(records=records, n_bootstrap=200, seed=77)
    r2 = HCTTReadOnlyEvaluator.evaluate_mode_bootstrap(records=records, n_bootstrap=200, seed=77)
    assert r1 == r2

    required_keys = {
        "metric_name",
        "class_ids",
        "resampling_unit",
        "independence_metadata_verified",
        "n_unique_source_clusters",
        "n_episodes",
        "n_timesteps",
        "n_strata",
        "strata_episode_counts",
        "n_bootstrap",
        "seed",
        "quantile_method",
        "point_estimate",
        "lcb95",
        "ci95_lower",
        "ci95_upper",
        "bootstrap_mean",
        "bootstrap_median",
        "bootstrap_std",
        "episodes_with_class",
        "zero_support_classes_in_sample",
        "absent_class_disclosure",
        "per_class",
        "confusion_matrix",
    }
    assert required_keys.issubset(set(r1.keys()))


def test_invalid_wrapper_arguments_rejected() -> None:
    """Verifies mutually exclusive and missing arguments fail explicitly."""
    records = _synthetic_records()
    with pytest.raises(ContractViolationError):
        HCTTReadOnlyEvaluator.evaluate_mode_bootstrap(
            records=records,
            episode_ids=["a"],
            strata=["s"],
            y_true=[0],
            y_pred=[0],
        )
    with pytest.raises(ContractViolationError):
        HCTTReadOnlyEvaluator.evaluate_mode_bootstrap()


def test_backward_compatibility_and_governance_locks_preserved() -> None:
    """Confirms existing thresholds and training execution locks remain untouched."""
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0
    assert BENCHMARK_ACCEPTANCE_TARGETS["contact_mode_macro_f1_min"] == 0.85

    runner = HCTTTrainingRunner()
    with pytest.raises(TrainingAuthorizationError):
        runner.train()
    for method_name in (
        "evaluate_hctt",
        "evaluate_final_holdout",
        "evaluate_strict_vs_masked",
        "evaluate_persistence_and_const_vel_baselines",
        "evaluate_mode_bootstrap",
    ):
        assert hasattr(HCTTReadOnlyEvaluator, method_name)
