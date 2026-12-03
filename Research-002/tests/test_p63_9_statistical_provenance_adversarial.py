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


def test_8_to_12_unequal_lengths_rare_absent_strata_repro_quantiles() -> None:
    """8-12: Unequal lengths, absent mode 4, malformed strata rejection, deterministic LCB95."""
    ep_short = EpisodeClassificationRecord("s", "stratum_a", np.array([0, 1, 2, 3], dtype=np.int64), np.array([0, 1, 2, 3], dtype=np.int64), "c1")
    ep_long = EpisodeClassificationRecord("l", "stratum_a", np.tile(np.array([0, 1, 2, 3], dtype=np.int64), 10), np.tile(np.array([0, 1, 2, 3], dtype=np.int64), 10), "c2")

    r1 = evaluate_episode_stratified_bootstrap([ep_short, ep_long], n_bootstrap=200, seed=17, return_replicates=True)
    r2 = evaluate_episode_stratified_bootstrap([ep_short, ep_long], n_bootstrap=200, seed=17, return_replicates=True)
    assert np.array_equal(r1["replicates"], r2["replicates"])
    assert r1["zero_support_classes_in_sample"] == [4]
    assert r1["lcb95"] == pytest.approx(float(np.percentile(r1["replicates"], 5.0, method="linear")), abs=1e-6)
    assert r1["n_timesteps"] == 44

    with pytest.raises(ContractViolationError):
        EpisodeClassificationRecord("bad_stratum", "", np.array([0], dtype=np.int64), np.array([0], dtype=np.int64))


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
