"""Synthetic adversarial tests for P63.9 statistical provenance & integration audit."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from world_model_vnext.contracts import (
    BENCHMARK_ACCEPTANCE_TARGETS,
    CompromisedHoldoutError,
    ContractViolationError,
    LOCKED_HCTT_CONFIG,
    REQUIRED_STATISTICAL_REPORT_KEYS,
    verify_redacted_benchmark_output,
)
from world_model_vnext.evaluator import HCTTReadOnlyEvaluator
from world_model_vnext.hctt import HCTTWorldModel
from world_model_vnext.runner import (
    EXECUTION_AUTHORIZED,
    HCTTTrainingRunner,
    TRAINING_PERMITTED,
    TrainingAuthorizationError,
)
from world_model_vnext.statistical_bootstrap import (
    EpisodeClassificationRecord,
    evaluate_episode_stratified_bootstrap,
    validate_cluster_independence,
    validate_episode_records,
)
from world_model_vnext.target_loader import AuditEpisodeTargets


def _ep(
    sid: str,
    cid: str,
    seed: int,
    prov: str,
    task: str = "peg_in_hole",
    stratum: str = "nominal",
    regime: str = "regime_a",
    modes: np.ndarray | None = None,
) -> AuditEpisodeTargets:
    m = modes if modes is not None else np.tile(np.array([0, 1, 2, 3], dtype=np.int64), 5)
    return AuditEpisodeTargets(
        sample_id=sid,
        canonical_episode_id=cid,
        seed=seed,
        task=task,
        stratum=stratum,
        regime=regime,
        provenance_hash=prov,
        modes=m,
        step_mu_true=np.full((len(m),), 0.4, dtype=np.float32),
        step_mass_kg=np.full((len(m),), 1.2, dtype=np.float32),
        initial_mu_true=0.4,
        initial_mass_kg=1.2,
    )


class _AdvTargetLoader:
    def __init__(self, targets: Dict[str, AuditEpisodeTargets]) -> None:
        self.targets_by_sample_id = targets
        self.is_compromised = False
        self.quarantine_status = "CLEAN"

    def assert_evaluation_eligible(self) -> None:
        if self.is_compromised:
            raise CompromisedHoldoutError("Compromised")

    def get_batch_targets(
        self,
        sample_ids: List[str],
        anchor_steps: List[int],
        future_mask: torch.Tensor,
        horizon: int = LOCKED_HCTT_CONFIG.max_future_horizon,
    ) -> Dict[str, Any]:
        bsz = len(sample_ids)
        t_modes = torch.full((bsz, horizon), -1, dtype=torch.long)
        t_mu = torch.zeros((bsz,), dtype=torch.float32)
        t_mass = torch.zeros((bsz,), dtype=torch.float32)
        strata = []
        for i, sid in enumerate(sample_ids):
            ep = self.targets_by_sample_id[sid]
            valid_n = int(future_mask[i].sum().item())
            t_modes[i, :valid_n] = torch.from_numpy(ep.modes[:valid_n])
            t_mu[i] = ep.initial_mu_true
            t_mass[i] = ep.initial_mass_kg
            strata.append(ep.stratum)
        return {"target_modes": t_modes, "target_mu": t_mu, "target_mass": t_mass, "strata": strata}


class _AdvDataset:
    def __init__(self, batches: List[Dict[str, Any]], sample_ids: List[str]) -> None:
        self._batches = batches
        self.windows = [SimpleNamespace(sample_id=sid) for sid in sample_ids]
        self.training_dirs = []
        self.dt_s = 0.01

    def __len__(self) -> int:
        return len(self.windows)

    def iter_homogeneous_batches(self, batch_size: int = 32, shuffle: bool = False) -> List[Dict[str, Any]]:
        return self._batches


def test_1_and_3_duplicate_canonical_id_across_sample_ids_rejected() -> None:
    """1 & 3: Different sample_ids or seeds referring to the same canonical_episode_id fail."""
    loader = _AdvTargetLoader(
        {
            "sid_0": _ep("sid_0", "canon_shared", 100, "hash_0"),
            "sid_1": _ep("sid_1", "canon_shared", 101, "hash_1"),
        }
    )
    buffers = {
        "sid_0": ([np.array([0, 1], dtype=np.int64)], [np.array([0, 1], dtype=np.int64)]),
        "sid_1": ([np.array([0, 1], dtype=np.int64)], [np.array([0, 1], dtype=np.int64)]),
    }
    with pytest.raises(ContractViolationError, match="canonical_episode_id"):
        HCTTReadOnlyEvaluator.build_episode_records_from_target_loader(buffers, loader)  # type: ignore[arg-type]


def test_2_duplicate_sample_ids_in_episode_records_rejected() -> None:
    """2: Duplicate sample_ids (episode_ids) are rejected by validate_episode_records."""
    r1 = EpisodeClassificationRecord("dup_sid", "s", np.array([0, 1], dtype=np.int64), np.array([0, 1], dtype=np.int64))
    r2 = EpisodeClassificationRecord("dup_sid", "s", np.array([2, 3], dtype=np.int64), np.array([2, 3], dtype=np.int64))
    with pytest.raises(ContractViolationError, match="Duplicate episode_id"):
        validate_episode_records([r1, r2])


def test_4_different_seeds_sharing_provenance_hash_rejected() -> None:
    """4: Different seeds sharing the same provenance_hash are rejected."""
    loader = _AdvTargetLoader(
        {
            "sid_0": _ep("sid_0", "canon_0", 100, "shared_prov"),
            "sid_1": _ep("sid_1", "canon_1", 101, "shared_prov"),
        }
    )
    buffers = {
        "sid_0": ([np.array([0, 1], dtype=np.int64)], [np.array([0, 1], dtype=np.int64)]),
        "sid_1": ([np.array([0, 1], dtype=np.int64)], [np.array([0, 1], dtype=np.int64)]),
    }
    with pytest.raises(ContractViolationError, match="provenance_hash"):
        HCTTReadOnlyEvaluator.build_episode_records_from_target_loader(buffers, loader)  # type: ignore[arg-type]


def test_5_repeated_windows_from_one_episode_produce_single_episode_record() -> None:
    """5: Multiple sliding windows from one episode aggregate into one episode record."""
    torch.manual_seed(0)
    model = HCTTWorldModel(LOCKED_HCTT_CONFIG)
    loader = _AdvTargetLoader({"only_sid": _ep("only_sid", "canon_0", 100, "hash_0")})
    # Two windows from the exact same episode 'only_sid'
    batch = {
        "sample_ids": ["only_sid", "only_sid"],
        "anchor_steps": [9, 10],
        "task": "peg_in_hole",
        "hist_states": torch.zeros((2, 10, 15), dtype=torch.float32),
        "hist_prev_actions": torch.zeros((2, 10, 6), dtype=torch.float32),
        "hist_wrenches": torch.zeros((2, 10, 6), dtype=torch.float32),
        "hist_mask": torch.ones((2, 10), dtype=torch.bool),
        "future_actions": torch.zeros((2, 20, 6), dtype=torch.float32),
        "future_mask": torch.ones((2, 20), dtype=torch.bool),
        "target_next_states": torch.zeros((2, 20, 15), dtype=torch.float32),
        "target_next_wrenches": torch.zeros((2, 20, 6), dtype=torch.float32),
    }
    ds = _AdvDataset([batch], ["only_sid", "only_sid"])
    ev = HCTTReadOnlyEvaluator(target_loader=loader)  # type: ignore[arg-type]
    report = ev.evaluate_hctt(model, ds, batch_size=2, bootstrap_replicates=50, bootstrap_seed=1)  # type: ignore[arg-type]
    assert report["contact_mode_bootstrap"]["n_episodes"] == 1
    assert report["contact_mode_bootstrap"]["n_unique_source_clusters"] == 1
    assert report["contact_mode_bootstrap"]["n_timesteps"] == 40  # 2 windows * 20 steps


def test_6_multiple_episodes_sharing_source_cluster_rejected() -> None:
    """6: Multiple episodes sharing a source_cluster_id fail independence check."""
    r1 = EpisodeClassificationRecord("e1", "s", np.array([0, 1], dtype=np.int64), np.array([0, 1], dtype=np.int64), "seed:5")
    r2 = EpisodeClassificationRecord("e2", "s", np.array([0, 1], dtype=np.int64), np.array([0, 1], dtype=np.int64), "seed:5")
    with pytest.raises(ContractViolationError, match="source_cluster_id"):
        validate_cluster_independence([r1, r2])


def test_7_missing_or_inconsistent_provenance_metadata_rejected() -> None:
    """7: Missing or empty provenance_hash / canonical_episode_id / seed fails."""
    loader = _AdvTargetLoader({"sid_0": _ep("sid_0", "canon_0", 100, "   ")})
    buffers = {"sid_0": ([np.array([0, 1], dtype=np.int64)], [np.array([0, 1], dtype=np.int64)])}
    with pytest.raises(ContractViolationError, match="provenance_hash"):
        HCTTReadOnlyEvaluator.build_episode_records_from_target_loader(buffers, loader)  # type: ignore[arg-type]


def _make_unequal_heterogeneous_records() -> List[EpisodeClassificationRecord]:
    """Three unequal-length episodes in one stratum with distinct confusion matrices (mode 4 absent)."""
    ep_short = EpisodeClassificationRecord(
        "s",
        "stratum_a",
        np.array([0, 1, 2, 3], dtype=np.int64),
        np.array([0, 1, 2, 3], dtype=np.int64),
        "c1",
    )
    ep_mid = EpisodeClassificationRecord(
        "m",
        "stratum_a",
        np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64),
        np.array([0, 0, 1, 1, 1, 0, 2, 2, 3, 3, 3, 2], dtype=np.int64),
        "c2",
    )
    ep_long = EpisodeClassificationRecord(
        "l",
        "stratum_a",
        np.array([0] * 6 + [1] * 6 + [2] * 6 + [3] * 6, dtype=np.int64),
        np.array([0] * 6 + [0] * 3 + [1] * 3 + [2] * 6 + [2] * 2 + [3] * 4, dtype=np.int64),
        "c3",
    )
    return [ep_short, ep_mid, ep_long]


def _assert_bootstrap_invariants(
    records: List[EpisodeClassificationRecord],
    eval_fn: Any,
    expected_point_estimate: float,
) -> None:
    """Shared statistical invariants that any valid episode-cluster bootstrap must satisfy."""
    r1 = eval_fn(records, n_bootstrap=500, seed=17, return_replicates=True)
    r2 = eval_fn(records, n_bootstrap=500, seed=17, return_replicates=True)
    assert np.array_equal(r1["replicates"], r2["replicates"])
    assert r1["point_estimate"] == pytest.approx(expected_point_estimate, abs=1e-5)

    # Nonconstant replicate distribution: must have > 1 distinct value and non-zero spread
    unique_scores = np.unique(np.round(r1["replicates"], 8))
    assert len(unique_scores) >= 4
    assert float(np.std(r1["replicates"])) > 0.01
    assert r1["ci95_lower"] < r1["ci95_upper"]
    assert r1["lcb95"] == pytest.approx(float(np.percentile(r1["replicates"], 5.0, method="linear")), abs=1e-6)


def test_8_to_12_unequal_lengths_rare_absent_strata_repro_quantiles() -> None:
    """8-12: Heterogeneous unequal-length episodes, absent mode 4, nonconstant replicates, LCB95."""
    records = _make_unequal_heterogeneous_records()
    # Independent hand-calculated pooled point estimate across 40 timesteps:
    # Mode 0: TP=9, FP=4, FN=1 -> 18/23; Mode 1: TP=6, FP=1, FN=4 -> 12/17;
    # Mode 2: TP=9, FP=3, FN=1 -> 9/11;  Mode 3: TP=7, FP=1, FN=3 -> 7/9; Mode 4: 0.0
    expected_point = ((18.0 / 23.0) + (12.0 / 17.0) + (9.0 / 11.0) + (7.0 / 9.0)) / 5.0

    _assert_bootstrap_invariants(records, evaluate_episode_stratified_bootstrap, expected_point)

    res = evaluate_episode_stratified_bootstrap(records, n_bootstrap=500, seed=17, return_replicates=True)
    assert res["n_timesteps"] == 40
    assert res["zero_support_classes_in_sample"] == [4]
    assert res["ci95_lower"] <= res["lcb95"] <= res["bootstrap_median"] <= res["ci95_upper"]

    with pytest.raises(ContractViolationError):
        EpisodeClassificationRecord("bad_stratum", "", np.array([0], dtype=np.int64), np.array([0], dtype=np.int64))


def test_adversarial_detection_of_broken_bootstrap_implementations() -> None:
    """Negative validation: proves invariants reject constant, unweighted, or timestep-level bugs."""
    records = _make_unequal_heterogeneous_records()
    expected_point = ((18.0 / 23.0) + (12.0 / 17.0) + (9.0 / 11.0) + (7.0 / 9.0)) / 5.0

    # 1. Broken implementation returning constant point estimate for all replicates
    def _broken_constant(recs: List[EpisodeClassificationRecord], n_bootstrap: int, seed: int, return_replicates: bool) -> Dict[str, Any]:
        out = evaluate_episode_stratified_bootstrap(recs, n_bootstrap=n_bootstrap, seed=seed, return_replicates=True)
        out["replicates"] = np.full(n_bootstrap, out["point_estimate"], dtype=np.float64)
        out["lcb95"] = out["point_estimate"]
        out["ci95_lower"] = out["point_estimate"]
        out["ci95_upper"] = out["point_estimate"]
        return out

    with pytest.raises(AssertionError):
        _assert_bootstrap_invariants(records, _broken_constant, expected_point)

    # 2. Broken implementation averaging episode F1s instead of aggregate CM
    def _broken_unweighted_episode_mean(recs: List[EpisodeClassificationRecord], n_bootstrap: int, seed: int, return_replicates: bool) -> Dict[str, Any]:
        from world_model_vnext.statistical_bootstrap import compute_macro_f1_from_confusion_matrix

        ep_f1s = [compute_macro_f1_from_confusion_matrix(r.confusion_matrix) for r in recs]
        rng = np.random.default_rng(seed)
        reps = np.array([float(np.mean(rng.choice(ep_f1s, size=len(ep_f1s), replace=True))) for _ in range(n_bootstrap)])
        return {
            "point_estimate": round(float(np.mean(ep_f1s)), 6),
            "replicates": reps,
            "lcb95": round(float(np.percentile(reps, 5.0, method="linear")), 6),
            "ci95_lower": round(float(np.percentile(reps, 2.5, method="linear")), 6),
            "ci95_upper": round(float(np.percentile(reps, 97.5, method="linear")), 6),
        }

    with pytest.raises(AssertionError):
        _assert_bootstrap_invariants(records, _broken_unweighted_episode_mean, expected_point)

    # 3. Broken timestep-level resampling (scrambles timesteps across episodes instead of keeping clusters intact)
    yt_all = np.concatenate([r.y_true for r in records])
    yp_all = np.concatenate([r.y_pred for r in records])
    rng = np.random.default_rng(17)
    from world_model_vnext.statistical_bootstrap import compute_macro_f1_from_confusion_matrix

    ts_reps = np.empty(500, dtype=np.float64)
    for b in range(500):
        idx = rng.integers(0, len(yt_all), size=len(yt_all))
        cm = np.bincount(yt_all[idx] * 5 + yp_all[idx], minlength=25).reshape(5, 5)
        ts_reps[b] = compute_macro_f1_from_confusion_matrix(cm)
    ep_res = evaluate_episode_stratified_bootstrap(records, n_bootstrap=500, seed=17, return_replicates=True)
    # Episode-level resampling of 3 episodes has at most C(3+3-1, 3) = 10 distinct multiset scores and hits 0.8
    assert len(np.unique(np.round(ep_res["replicates"], 8))) <= 10
    assert np.any(np.isclose(ep_res["replicates"], 0.8))
    # Timestep-level resampling breaks cluster structure, producing > 50 scrambled scores
    assert len(np.unique(np.round(ts_reps, 8))) > 50


def test_13_to_15_schema_leakage_and_governance_locks() -> None:
    """13-15: Report schema completeness, leakage rejection, and governance locks."""
    assert TRAINING_PERMITTED == 0
    assert EXECUTION_AUTHORIZED == 0
    assert BENCHMARK_ACCEPTANCE_TARGETS["contact_mode_macro_f1_min"] == 0.85
    with pytest.raises(TrainingAuthorizationError):
        HCTTTrainingRunner().train()

    ep = EpisodeClassificationRecord("e1", "s", np.array([0, 1, 2, 3, 4], dtype=np.int64), np.array([0, 1, 2, 3, 4], dtype=np.int64), "c1")
    stat = evaluate_episode_stratified_bootstrap([ep], n_bootstrap=20, seed=1)
    assert REQUIRED_STATISTICAL_REPORT_KEYS.issubset(set(stat.keys()))
    report = {"contact_mode_bootstrap": stat}
    verify_redacted_benchmark_output(report)

    leaked_stat = dict(stat)
    leaked_stat["episode_ids"] = ["e1"]
    with pytest.raises(ContractViolationError):
        verify_redacted_benchmark_output({"contact_mode_bootstrap": leaked_stat})
